/**
 * Dried Wheat Grain Detection Engine (Pure JS, Offline-First)
 *
 * Pipeline:
 * 1. Illumination-flattened background estimation (robust to uneven lighting & shadows)
 * 2. Dried wheat color/chroma + luminance foreground scoring (suppresses neutral gray drop shadows)
 * 3. Otsu + user-adjustable adaptive thresholding inside ROI
 * 4. Despeckle + interior specular hole filling
 * 5. Exact 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher O(N))
 * 6. Connected components + valley-validated peak detection for separating touching grains
 */

(function (global) {
  'use strict';

  const DEFAULT_OPTIONS = {
    bgMode: 'auto',          // 'auto' | 'light' | 'dark'
    sensitivity: 0,          // -50..50 (higher detects fainter grains)
    splitStrength: 55,       // 0..100 (higher splits touching grains more aggressively)
    minSizeRatio: 28,        // 5..80 (% of median single grain area)
    roi: null                // { x, y, w, h } normalized 0..1 or null for full image
  };

  /**
   * Downsample ImageData if larger than maxDim to keep mobile inference fast (<150ms).
   */
  function downsampleImageData(imageData, maxDim) {
    const { width, height, data } = imageData;
    const scale = Math.min(1, maxDim / Math.max(width, height));
    if (scale >= 0.999) {
      return { width, height, data, scale: 1 };
    }
    const nw = Math.max(1, Math.round(width * scale));
    const nh = Math.max(1, Math.round(height * scale));
    const out = new Uint8ClampedArray(nw * nh * 4);

    // Area-averaged box sampling for clean anti-aliased edges
    const rx = width / nw;
    const ry = height / nh;
    for (let y = 0; y < nh; y++) {
      const sy0 = Math.floor(y * ry);
      const sy1 = Math.min(height, Math.max(sy0 + 1, Math.ceil((y + 1) * ry)));
      for (let x = 0; x < nw; x++) {
        const sx0 = Math.floor(x * rx);
        const sx1 = Math.min(width, Math.max(sx0 + 1, Math.ceil((x + 1) * rx)));
        let r = 0, g = 0, b = 0, count = 0;
        for (let sy = sy0; sy < sy1; sy++) {
          let idx = (sy * width + sx0) * 4;
          for (let sx = sx0; sx < sx1; sx++) {
            r += data[idx];
            g += data[idx + 1];
            b += data[idx + 2];
            idx += 4;
            count++;
          }
        }
        const di = (y * nw + x) * 4;
        out[di] = r / count;
        out[di + 1] = g / count;
        out[di + 2] = b / count;
        out[di + 3] = 255;
      }
    }
    return { width: nw, height: nh, data: out, scale };
  }

  /**
   * Estimate dominant background RGB using a 3D quantized histogram mode (16 bins per channel).
   * Biased slightly toward outer margins where background is typically exposed.
   */
  function estimateBackgroundColor(data, w, h, x0, y0, x1, y1) {
    const bins = new Uint32Array(16 * 16 * 16);
    const sumR = new Float64Array(16 * 16 * 16);
    const sumG = new Float64Array(16 * 16 * 16);
    const sumB = new Float64Array(16 * 16 * 16);

    const step = Math.max(1, Math.floor(Math.min(x1 - x0, y1 - y0) / 120));
    const marginX = (x1 - x0) * 0.12;
    const marginY = (y1 - y0) * 0.12;

    for (let y = y0; y < y1; y += step) {
      const nearY = (y - y0 < marginY) || (y1 - y < marginY);
      for (let x = x0; x < x1; x += step) {
        const nearX = (x - x0 < marginX) || (x1 - x < marginX);
        const weight = (nearX || nearY) ? 3 : 1;
        const idx = (y * w + x) * 4;
        const r = data[idx], g = data[idx + 1], b = data[idx + 2];
        const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
        bins[key] += weight;
        sumR[key] += r * weight;
        sumG[key] += g * weight;
        sumB[key] += b * weight;
      }
    }

    let bestKey = 0;
    let bestCount = 0;
    for (let k = 0; k < bins.length; k++) {
      if (bins[k] > bestCount) {
        bestCount = bins[k];
        bestKey = k;
      }
    }

    const r = bestCount > 0 ? sumR[bestKey] / bestCount : 230;
    const g = bestCount > 0 ? sumG[bestKey] / bestCount : 230;
    const b = bestCount > 0 ? sumB[bestKey] / bestCount : 230;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    return { r, g, b, lum };
  }

  /**
   * Build a coarse local background field (gridW x gridH) using extreme-percentile cell sampling
   * so uneven lighting/vignettes are removed without being pulled by dense grain clusters.
   */
  function buildIlluminationField(data, w, h, mode, globalBg) {
    const gw = 24;
    const gh = Math.max(12, Math.round(gw * (h / w)));
    const gridR = new Float32Array(gw * gh);
    const gridG = new Float32Array(gw * gh);
    const gridB = new Float32Array(gw * gh);

    const cellW = w / gw;
    const cellH = h / gh;

    for (let gy = 0; gy < gh; gy++) {
      const sy0 = Math.floor(gy * cellH);
      const sy1 = Math.min(h, Math.ceil((gy + 1) * cellH));
      for (let gx = 0; gx < gw; gx++) {
        const sx0 = Math.floor(gx * cellW);
        const sx1 = Math.min(w, Math.ceil((gx + 1) * cellW));

        // Sample cell pixels by luminance (for light/dark) or distance to globalBg
        let bestScore = -1e9;
        let pickR = globalBg.r, pickG = globalBg.g, pickB = globalBg.b;
        const stepX = Math.max(1, Math.floor((sx1 - sx0) / 8));
        const stepY = Math.max(1, Math.floor((sy1 - sy0) / 8));

        // Keep top-K closest to background polarity to avoid single hot-pixel outliers
        const samples = [];
        for (let y = sy0; y < sy1; y += stepY) {
          for (let x = sx0; x < sx1; x += stepX) {
            const idx = (y * w + x) * 4;
            const r = data[idx], g = data[idx + 1], b = data[idx + 2];
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let score;
            if (mode === 'light') {
              // Prefer brightest, least warm-saturated pixels (true light background)
              const warmth = Math.abs((0.65 * r + 0.35 * g) - b);
              score = lum - warmth * 0.6;
            } else if (mode === 'dark') {
              // Prefer darkest, least warm-saturated pixels (true dark background)
              const warmth = Math.max(0, (0.65 * r + 0.35 * g) - b);
              score = -lum - warmth * 0.5;
            } else {
              // Closest to dominant global background color
              const dr = r - globalBg.r, dg = g - globalBg.g, db = b - globalBg.b;
              score = -(dr * dr + dg * dg + db * db);
            }
            samples.push({ score, r, g, b });
            if (score > bestScore) bestScore = score;
          }
        }

        if (samples.length > 0) {
          samples.sort((a, b) => b.score - a.score);
          const take = Math.max(1, Math.min(6, Math.ceil(samples.length * 0.2)));
          let sr = 0, sg = 0, sb = 0;
          for (let i = 0; i < take; i++) {
            sr += samples[i].r;
            sg += samples[i].g;
            sb += samples[i].b;
          }
          pickR = sr / take;
          pickG = sg / take;
          pickB = sb / take;

          // Guard against a cell completely covered by wheat: blend gently toward globalBg if too far
          const distToGlobal = Math.hypot(pickR - globalBg.r, pickG - globalBg.g, pickB - globalBg.b);
          if (distToGlobal > 55) {
            const blend = Math.min(0.85, (distToGlobal - 55) / 80);
            pickR = pickR * (1 - blend) + globalBg.r * blend;
            pickG = pickG * (1 - blend) + globalBg.g * blend;
            pickB = pickB * (1 - blend) + globalBg.b * blend;
          }
        }

        const gi = gy * gw + gx;
        gridR[gi] = pickR;
        gridG[gi] = pickG;
        gridB[gi] = pickB;
      }
    }

    // Smooth the coarse illumination field (2 passes of 3x3 box blur)
    const smooth = (src) => {
      const tmp = new Float32Array(src.length);
      for (let pass = 0; pass < 2; pass++) {
        const input = pass === 0 ? src : tmp;
        const output = pass === 0 ? tmp : src;
        for (let y = 0; y < gh; y++) {
          for (let x = 0; x < gw; x++) {
            let s = 0, c = 0;
            for (let dy = -1; dy <= 1; dy++) {
              const ny = y + dy;
              if (ny < 0 || ny >= gh) continue;
              for (let dx = -1; dx <= 1; dx++) {
                const nx = x + dx;
                if (nx < 0 || nx >= gw) continue;
                s += input[ny * gw + nx];
                c++;
              }
            }
            output[y * gw + x] = s / c;
          }
        }
      }
    };
    smooth(gridR);
    smooth(gridG);
    smooth(gridB);

    return { gw, gh, gridR, gridG, gridB };
  }

  /**
   * Compute per-pixel foreground score (0..255) specialized for dried wheat kernels.
   */
  function computeWheatScoreMap(data, w, h, x0, y0, x1, y1, mode, field) {
    const score = new Uint8Array(w * h);
    const { gw, gh, gridR, gridG, gridB } = field;

    for (let y = y0; y < y1; y++) {
      const fy = ((y + 0.5) / h) * gh - 0.5;
      const gy0 = Math.max(0, Math.min(gh - 1, Math.floor(fy)));
      const gy1 = Math.min(gh - 1, gy0 + 1);
      const wy = Math.max(0, Math.min(1, fy - gy0));

      for (let x = x0; x < x1; x++) {
        const fx = ((x + 0.5) / w) * gw - 0.5;
        const gx0 = Math.max(0, Math.min(gw - 1, Math.floor(fx)));
        const gx1 = Math.min(gw - 1, gx0 + 1);
        const wx = Math.max(0, Math.min(1, fx - gx0));

        const i00 = gy0 * gw + gx0;
        const i10 = gy0 * gw + gx1;
        const i01 = gy1 * gw + gx0;
        const i11 = gy1 * gw + gx1;

        const w00 = (1 - wx) * (1 - wy);
        const w10 = wx * (1 - wy);
        const w01 = (1 - wx) * wy;
        const w11 = wx * wy;

        const bgR = gridR[i00] * w00 + gridR[i10] * w10 + gridR[i01] * w01 + gridR[i11] * w11;
        const bgG = gridG[i00] * w00 + gridG[i10] * w10 + gridG[i01] * w01 + gridG[i11] * w11;
        const bgB = gridB[i00] * w00 + gridB[i10] * w10 + gridB[i01] * w01 + gridB[i11] * w11;

        const pIdx = y * w + x;
        const idx = pIdx * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];

        let val = 0;
        if (mode === 'light') {
          // On white/light paper:
          // - Neutral gray drop shadows have small lumDrop (8..26) and ~0 warm chroma.
          // - Dried wheat body has strong lumDrop (55..120) AND warm chroma (45..100).
          // - Dark longitudinal wheat crease has very high lumDrop (110..180).
          // Combining weighted lumDrop + chroma keeps the entire kernel (including crease)
          // solid without saturating at 255 while cleanly rejecting neutral paper shadows.
          const dR = Math.max(0, bgR - r);
          const dG = Math.max(0, bgG - g);
          const dB = Math.max(0, bgB - b);
          const lumDrop = 0.25 * dR + 0.35 * dG + 0.40 * dB;
          const chromaWarm = Math.max(0, (r - b) - (bgR - bgB));
          // Suppress soft neutral gray shadows (low chroma AND low-to-moderate lumDrop)
          const shadowPenalty = (chromaWarm < 14 && lumDrop < 45) ? (14 - chromaWarm) * 1.1 : 0;
          val = lumDrop * 0.62 + chromaWarm * 0.58 - shadowPenalty;
        } else if (mode === 'dark') {
          // On dark cloth/tray: dried wheat is brighter & warmer than the surface
          const dR = Math.max(0, r - bgR);
          const dG = Math.max(0, g - bgG);
          const dB = Math.max(0, b - bgB);
          const lumRise = 0.48 * dR + 0.38 * dG + 0.14 * dB;
          const chromaWarm = Math.max(0, (r - b) - (bgR - bgB));
          val = lumRise * 0.72 + chromaWarm * 0.45;
        } else {
          // Mid-tone or colored mat (e.g. green/blue cutting mat)
          const dr = r - bgR;
          const dg = g - bgG;
          const db = b - bgB;
          const colorDist = Math.sqrt(0.35 * dr * dr + 0.40 * dg * dg + 0.25 * db * db);
          const chromaWarm = Math.max(0, (r - b) - (bgR - bgB));
          val = colorDist * 0.68 + chromaWarm * 0.42;
        }

        score[pIdx] = val > 255 ? 255 : (val < 0 ? 0 : val);
      }
    }
    return score;
  }

  /**
   * Compute Otsu threshold over score map inside ROI.
   */
  function computeOtsuThreshold(score, w, x0, y0, x1, y1) {
    const hist = new Uint32Array(256);
    let total = 0;
    for (let y = y0; y < y1; y++) {
      let row = y * w + x0;
      for (let x = x0; x < x1; x++) {
        hist[score[row++]]++;
        total++;
      }
    }
    if (total === 0) return 36;

    let sumAll = 0;
    for (let i = 0; i < 256; i++) sumAll += i * hist[i];

    let sumB = 0;
    let wB = 0;
    let maxVar = -1;
    let threshold = 36;

    // Pre-accumulate bins 0..7 into background class so zero-score paper pixels are included
    for (let i = 0; i < 8; i++) {
      wB += hist[i];
      sumB += i * hist[i];
    }

    for (let t = 8; t < 220; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t];
      const mB = sumB / wB;
      const mF = (sumAll - sumB) / wF;
      const diff = mB - mF;
      const betweenVar = wB * wF * diff * diff;
      if (betweenVar > maxVar) {
        maxVar = betweenVar;
        threshold = t;
      }
    }
    return Math.max(16, Math.min(180, threshold));
  }

  /**
   * Clean binary mask:
   * 1. Remove isolated dust pixels (3x3 majority/despeckle)
   * 2. Fill interior specular holes via border flood-fill
   */
  function cleanBinaryMask(mask, w, h, x0, y0, x1, y1) {
    const tmp = new Uint8Array(w * h);

    // 1. Lightweight 3x3 despeckle (requires >= 3 of 8 neighbors to keep, or >= 5 to bridge 1px crease)
    for (let y = y0 + 1; y < y1 - 1; y++) {
      const row = y * w;
      for (let x = x0 + 1; x < x1 - 1; x++) {
        const i = row + x;
        const n =
          mask[i - w - 1] + mask[i - w] + mask[i - w + 1] +
          mask[i - 1] + mask[i + 1] +
          mask[i + w - 1] + mask[i + w] + mask[i + w + 1];
        if (mask[i]) {
          tmp[i] = n >= 3 ? 1 : 0;
        } else {
          tmp[i] = n >= 5 ? 1 : 0;
        }
      }
    }

    // 2. Fill interior holes by flood-filling background (0) from ROI borders
    const bgVisited = new Uint8Array(w * h);
    const queue = new Int32Array(w * h);
    let qHead = 0, qTail = 0;

    const pushIfBg = (x, y) => {
      const i = y * w + x;
      if (!tmp[i] && !bgVisited[i]) {
        bgVisited[i] = 1;
        queue[qTail++] = i;
      }
    };

    for (let x = x0; x < x1; x++) {
      pushIfBg(x, y0);
      pushIfBg(x, y1 - 1);
    }
    for (let y = y0; y < y1; y++) {
      pushIfBg(x0, y);
      pushIfBg(x1 - 1, y);
    }

    while (qHead < qTail) {
      const i = queue[qHead++];
      const x = i % w;
      const y = (i - x) / w;
      if (x > x0) pushIfBg(x - 1, y);
      if (x + 1 < x1) pushIfBg(x + 1, y);
      if (y > y0) pushIfBg(x, y - 1);
      if (y + 1 < y1) pushIfBg(x, y + 1);
    }

    // Any pixel inside ROI not reached by border flood-fill is foreground or an interior hole
    for (let y = y0; y < y1; y++) {
      let i = y * w + x0;
      for (let x = x0; x < x1; x++, i++) {
        mask[i] = bgVisited[i] ? 0 : 1;
      }
    }
  }

  /**
   * 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012).
   */
  function edt1D(f, n, d, v, z) {
    let k = 0;
    v[0] = 0;
    z[0] = -1e15;
    z[1] = 1e15;
    for (let q = 1; q < n; q++) {
      let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = 1e15;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
      while (z[k + 1] < q) k++;
      const dq = q - v[k];
      d[q] = dq * dq + f[v[k]];
    }
  }

  /**
   * Exact 2D Euclidean Distance Transform for foreground pixels (mask[i] === 1).
   * Returns Float32Array of Euclidean distance to nearest background pixel.
   */
  function computeEDT(mask, w, h) {
    const INF = 1e9;
    const dist = new Float32Array(w * h);
    const maxN = Math.max(w, h);
    const f = new Float32Array(maxN);
    const d = new Float32Array(maxN);
    const v = new Int32Array(maxN);
    const z = new Float32Array(maxN + 1);

    // Transform along columns
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        f[y] = mask[y * w + x] ? INF : 0;
      }
      edt1D(f, h, d, v, z);
      for (let y = 0; y < h; y++) {
        dist[y * w + x] = d[y];
      }
    }

    // Transform along rows
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        f[x] = dist[row + x];
      }
      edt1D(f, w, d, v, z);
      for (let x = 0; x < w; x++) {
        dist[row + x] = Math.sqrt(d[x]);
      }
    }

    return dist;
  }

  /**
   * Mild separable box blur on EDT map (masked to foreground) to suppress jitter peaks
   * along the central ridge of elongated wheat kernels.
   */
  function smoothEDT(dist, mask, w, h, radius) {
    if (radius <= 0) return dist;
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);

    // Horizontal pass
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        if (!mask[row + x]) continue;
        let sum = 0, cnt = 0;
        const lx = Math.max(0, x - radius);
        const rx = Math.min(w - 1, x + radius);
        for (let nx = lx; nx <= rx; nx++) {
          sum += dist[row + nx];
          cnt++;
        }
        tmp[row + x] = sum / cnt;
      }
    }

    // Vertical pass
    for (let y = 0; y < h; y++) {
      const row = y * w;
      const ty = Math.max(0, y - radius);
      const by = Math.min(h - 1, y + radius);
      for (let x = 0; x < w; x++) {
        if (!mask[row + x]) continue;
        let sum = 0, cnt = 0;
        for (let ny = ty; ny <= by; ny++) {
          sum += tmp[ny * w + x];
          cnt++;
        }
        out[row + x] = sum / cnt;
      }
    }
    return out;
  }

  /**
   * Connected components extraction (4-connectivity).
   */
  function extractComponents(mask, w, h, x0, y0, x1, y1) {
    const labels = new Int32Array(w * h);
    const queue = new Int32Array(w * h);
    const components = [];
    let nextLabel = 1;

    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const start = y * w + x;
        if (!mask[start] || labels[start]) continue;

        const label = nextLabel++;
        let qHead = 0, qTail = 0;
        queue[qTail++] = start;
        labels[start] = label;

        let area = 0;
        let sumX = 0, sumY = 0;
        let minX = x, maxX = x, minY = y, maxY = y;

        while (qHead < qTail) {
          const i = queue[qHead++];
          const cx = i % w;
          const cy = (i - cx) / w;
          area++;
          sumX += cx;
          sumY += cy;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          // 4-neighbors
          if (cx > x0) {
            const ni = i - 1;
            if (mask[ni] && !labels[ni]) { labels[ni] = label; queue[qTail++] = ni; }
          }
          if (cx + 1 < x1) {
            const ni = i + 1;
            if (mask[ni] && !labels[ni]) { labels[ni] = label; queue[qTail++] = ni; }
          }
          if (cy > y0) {
            const ni = i - w;
            if (mask[ni] && !labels[ni]) { labels[ni] = label; queue[qTail++] = ni; }
          }
          if (cy + 1 < y1) {
            const ni = i + w;
            if (mask[ni] && !labels[ni]) { labels[ni] = label; queue[qTail++] = ni; }
          }
        }

        components.push({
          label,
          area,
          cx: sumX / area,
          cy: sumY / area,
          minX, maxX, minY, maxY
        });
      }
    }
    return { labels, components };
  }

  /**
   * Sample the minimum EDT value along the straight line between two points.
   */
  function minAlongSegment(edt, w, x1, y1, x2, y2) {
    const dist = Math.hypot(x2 - x1, y2 - y1);
    const steps = Math.max(4, Math.ceil(dist * 1.5));
    let minVal = Infinity;
    for (let s = 1; s < steps; s++) {
      const t = s / steps;
      const sx = Math.round(x1 + (x2 - x1) * t);
      const sy = Math.round(y1 + (y2 - y1) * t);
      const v = edt[sy * w + sx];
      if (v < minVal) minVal = v;
    }
    return minVal;
  }

  /**
   * Main detection entry point.
   */
  function detectWheatGrains(imageData, userOptions) {
    const t0 = performance.now();
    const opts = Object.assign({}, DEFAULT_OPTIONS, userOptions || {});

    const { width: w, height: h, data } = downsampleImageData(imageData, 960);

    // Resolve ROI pixel bounds
    const roi = opts.roi || { x: 0, y: 0, w: 1, h: 1 };
    const x0 = Math.max(0, Math.min(w - 2, Math.floor(roi.x * w)));
    const y0 = Math.max(0, Math.min(h - 2, Math.floor(roi.y * h)));
    const x1 = Math.max(x0 + 2, Math.min(w, Math.ceil((roi.x + roi.w) * w)));
    const y1 = Math.max(y0 + 2, Math.min(h, Math.ceil((roi.y + roi.h) * h)));

    // 1. Estimate background & effective mode
    const globalBg = estimateBackgroundColor(data, w, h, x0, y0, x1, y1);
    let effectiveMode = opts.bgMode;
    if (effectiveMode === 'auto') {
      if (globalBg.lum >= 145) {
        effectiveMode = 'light';
      } else if (globalBg.lum <= 95) {
        effectiveMode = 'dark';
      } else {
        effectiveMode = 'color';
      }
    }

    // 2. Illumination-flattened background field + dried wheat score map
    const field = buildIlluminationField(data, w, h, effectiveMode, globalBg);
    const score = computeWheatScoreMap(data, w, h, x0, y0, x1, y1, effectiveMode, field);

    // 3. Adaptive threshold (Otsu calibrated to preserve narrow gaps between touching kernels)
    const otsu = computeOtsuThreshold(score, w, x0, y0, x1, y1);
    const baseThreshold = otsu * 0.96;
    const sensFactor = opts.sensitivity >= 0
      ? 1 - (opts.sensitivity / 50) * 0.48
      : 1 + (-opts.sensitivity / 50) * 0.75;
    const threshold = Math.max(12, Math.min(200, Math.round(baseThreshold * sensFactor)));

    const mask = new Uint8Array(w * h);
    for (let y = y0; y < y1; y++) {
      let i = y * w + x0;
      for (let x = x0; x < x1; x++, i++) {
        if (score[i] >= threshold) mask[i] = 1;
      }
    }

    // 4. Despeckle & fill specular reflection holes
    cleanBinaryMask(mask, w, h, x0, y0, x1, y1);

    // 5. Connected components
    const { labels, components } = extractComponents(mask, w, h, x0, y0, x1, y1);

    // Absolute noise floor (tiny specks < 16px at working resolution)
    const validComps = components.filter((c) => c.area >= 16);
    if (validComps.length === 0) {
      return {
        points: [],
        meta: {
          detectedBgMode: effectiveMode,
          otsuThreshold: otsu,
          usedThreshold: threshold,
          medianGrainAreaPx: 0,
          medianGrainRadiusNorm: 0.012,
          elapsedMs: Math.round(performance.now() - t0),
          workWidth: w,
          workHeight: h
        }
      };
    }

    // Compute EDT for distance-based splitting & robust grain radius estimate
    const rawEdt = computeEDT(mask, w, h);

    // Estimate typical single-grain area robustly: ignore tiny dust (<25% of p75) before taking median
    const allAreas = validComps.map((c) => c.area).sort((a, b) => a - b);
    const p75Area = allAreas[Math.floor(allAreas.length * 0.75)];
    const coreAreas = allAreas.filter((a) => a >= p75Area * 0.25);
    const medArea = coreAreas.length > 0
      ? coreAreas[Math.floor(coreAreas.length * 0.45)]
      : allAreas[Math.floor(allAreas.length * 0.5)];

    // Compute per-component max EDT to get typical grain half-width (minor radius)
    const compMaxEdt = new Float32Array(components.length + 1);
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        const lbl = labels[row + x];
        if (lbl > 0) {
          const d = rawEdt[row + x];
          if (d > compMaxEdt[lbl]) compMaxEdt[lbl] = d;
        }
      }
    }

    const coreRadii = validComps
      .filter((c) => c.area >= p75Area * 0.25)
      .map((c) => compMaxEdt[c.label])
      .sort((a, b) => a - b);
    const medMinorR = Math.max(
      2.5,
      coreRadii.length > 0 ? coreRadii[Math.floor(coreRadii.length * 0.48)] : 6
    );
    const equivR = Math.sqrt(medArea / Math.PI);

    // Light EDT smoothing preserves waist valleys between side-by-side touching grains
    const smoothRadius = Math.max(1, Math.min(3, Math.round(medMinorR * 0.16)));
    const edt = smoothEDT(rawEdt, mask, w, h, smoothRadius);

    // Size filter based on user slider minSizeRatio (5..80 % of median grain area)
    const minAreaPx = Math.max(16, Math.round(medArea * (opts.minSizeRatio / 100)));

    // Splitting parameters controlled by splitStrength (0..100, default 55)
    const splitNorm = Math.max(0, Math.min(100, opts.splitStrength)) / 100;
    const clusterAreaFactor = 1.56 - splitNorm * 0.36;         // 1.56 down to 1.20 (at 55 => 1.36)
    const minPeakDist = medMinorR * (1.68 - splitNorm * 0.62); // 1.68R down to 1.06R (at 55 => 1.34R)
    const valleyThreshold = 0.76 + splitNorm * 0.21;           // 0.76 up to 0.97 (at 55 => 0.88)
    const minPeakHeight = Math.max(2.0, medMinorR * (0.54 - splitNorm * 0.18));
    const localMaxWin = Math.max(2, Math.min(6, Math.round(medMinorR * 0.32)));

    const points = [];
    let nextId = 1;
    const diag = Math.hypot(w, h);

    for (let ci = 0; ci < validComps.length; ci++) {
      const comp = validComps[ci];
      if (comp.area < minAreaPx) continue;

      const bboxSpan = Math.hypot(comp.maxX - comp.minX, comp.maxY - comp.minY);
      const isPotentialCluster = splitNorm > 0.05 && (
        comp.area > medArea * clusterAreaFactor ||
        (comp.area > medArea * 1.30 && bboxSpan > medMinorR * 5.6)
      );

      if (!isPotentialCluster) {
        // Place dot at highest EDT pixel (guaranteed inside the grain) blended gently with centroid
        let bestX = comp.cx, bestY = comp.cy, bestD = -1;
        for (let y = comp.minY; y <= comp.maxY; y++) {
          const row = y * w;
          for (let x = comp.minX; x <= comp.maxX; x++) {
            if (labels[row + x] === comp.label) {
              const d = edt[row + x];
              if (d > bestD) {
                bestD = d;
                bestX = x;
                bestY = y;
              }
            }
          }
        }
        const px = bestX * 0.65 + comp.cx * 0.35;
        const py = bestY * 0.65 + comp.cy * 0.35;
        points.push({
          id: nextId++,
          x: px / w,
          y: py / h,
          r: Math.max(2.5, bestD) / diag,
          source: 'auto',
          cluster: false
        });
        continue;
      }

      // Touching cluster path: find all local maxima in smoothed EDT inside this component
      const candidates = [];
      for (let y = comp.minY; y <= comp.maxY; y++) {
        const row = y * w;
        for (let x = comp.minX; x <= comp.maxX; x++) {
          const idx = row + x;
          if (labels[idx] !== comp.label) continue;
          const val = edt[idx];
          if (val < minPeakHeight) continue;

          // Check if strictly/weakly local maximum in window
          let isMax = true;
          const wy0 = Math.max(comp.minY, y - localMaxWin);
          const wy1 = Math.min(comp.maxY, y + localMaxWin);
          const wx0 = Math.max(comp.minX, x - localMaxWin);
          const wx1 = Math.min(comp.maxX, x + localMaxWin);

          for (let ny = wy0; ny <= wy1 && isMax; ny++) {
            const nrow = ny * w;
            for (let nx = wx0; nx <= wx1; nx++) {
              if (nx === x && ny === y) continue;
              const nval = edt[nrow + nx];
              if (nval > val || (nval === val && (ny < y || (ny === y && nx < x)))) {
                isMax = false;
                break;
              }
            }
          }
          if (isMax) {
            candidates.push({ x, y, d: val });
          }
        }
      }

      // Sort strongest peaks first
      candidates.sort((a, b) => b.d - a.d);

      // Accept peaks that are well-separated AND separated by a genuine EDT valley (or long end-to-end span)
      const accepted = [];
      for (let k = 0; k < candidates.length; k++) {
        const cand = candidates[k];
        let keep = true;
        for (let a = 0; a < accepted.length; a++) {
          const prev = accepted[a];
          const dist = Math.hypot(cand.x - prev.x, cand.y - prev.y);
          if (dist < minPeakDist) {
            keep = false;
            break;
          }
          // Check EDT valley between candidate and existing peak
          const valley = minAlongSegment(edt, w, cand.x, cand.y, prev.x, prev.y);
          const minH = Math.min(cand.d, prev.d);
          const ratio = minH > 0 ? valley / minH : 1;
          // If the bridge stays thick (no pinch) AND peaks aren't far apart end-to-end, merge as 1 grain
          if (ratio > valleyThreshold && dist < medMinorR * 3.4) {
            keep = false;
            break;
          }
        }
        if (keep) {
          accepted.push(cand);
        }
      }

      if (accepted.length === 0) {
        points.push({
          id: nextId++,
          x: comp.cx / w,
          y: comp.cy / h,
          r: medMinorR / diag,
          source: 'auto',
          cluster: false
        });
      } else {
        const isCluster = accepted.length > 1;
        for (let a = 0; a < accepted.length; a++) {
          const p = accepted[a];
          points.push({
            id: nextId++,
            x: p.x / w,
            y: p.y / h,
            r: Math.max(2.5, p.d) / diag,
            source: 'auto',
            cluster: isCluster
          });
        }
      }
    }

    // Sort points cleanly top-to-bottom in reading bands so numbering (1, 2, 3...) is easy to visually verify!
    const bandH = Math.max(0.025, (equivR * 2.2) / h);
    points.sort((a, b) => {
      const bandA = Math.floor(a.y / bandH);
      const bandB = Math.floor(b.y / bandH);
      if (bandA !== bandB) return bandA - bandB;
      return a.x - b.x;
    });
    points.forEach((p, idx) => { p.id = idx + 1; });

    return {
      points,
      meta: {
        detectedBgMode: effectiveMode,
        otsuThreshold: otsu,
        usedThreshold: threshold,
        medianGrainAreaPx: medArea,
        medianGrainRadiusNorm: equivR / diag,
        elapsedMs: Math.round(performance.now() - t0),
        workWidth: w,
        workHeight: h
      }
    };
  }

  global.WheatDetector = {
    detectWheatGrains,
    DEFAULT_OPTIONS
  };
})(typeof window !== 'undefined' ? window : globalThis);
