/**
 * Dried Wheat Grain Detection Engine v2.0 (Pure JS, Offline-First)
 *
 * Pipeline:
 * 1. Illumination-flattened background estimation (robust to uneven lighting & metal pan glare)
 * 2. Dried wheat warm-chroma + luminance foreground scoring (strongly suppresses neutral gray
 *    metal rims, drop shadows, and non-wheat foreign colors like magenta/green packaging)
 * 3. Otsu + signal-floor adaptive thresholding inside ROI
 * 4. Despeckle + interior specular hole filling
 * 5. Exact 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher O(N))
 * 6. Robust isolated-grain scale estimation (unbiased by large dense clusters)
 * 7. Hybrid peak detection: EDT + local bright-center DoG ridge for dense touching piles
 * 8. Post-peak chromatic verification around each kernel core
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
   * Downsample ImageData if larger than maxDim to keep mobile inference fast (<180ms).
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
   */
  function estimateBackgroundColor(data, w, h, x0, y0, x1, y1) {
    const bins = new Uint32Array(16 * 16 * 16);
    const sumR = new Float64Array(16 * 16 * 16);
    const sumG = new Float64Array(16 * 16 * 16);
    const sumB = new Float64Array(16 * 16 * 16);

    const step = Math.max(1, Math.floor(Math.min(x1 - x0, y1 - y0) / 120));
    const marginX = (x1 - x0) * 0.14;
    const marginY = (y1 - y0) * 0.14;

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
    const warm = (0.68 * r + 0.32 * g) - b;
    return { r, g, b, lum, warm };
  }

  /**
   * Build a coarse local background field (gridW x gridH) using extreme-percentile cell sampling
   * so uneven lighting/vignettes/metal pan reflections are flattened without being pulled by grains.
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

        let pickR = globalBg.r, pickG = globalBg.g, pickB = globalBg.b;
        const stepX = Math.max(1, Math.floor((sx1 - sx0) / 8));
        const stepY = Math.max(1, Math.floor((sy1 - sy0) / 8));

        const samples = [];
        for (let y = sy0; y < sy1; y += stepY) {
          for (let x = sx0; x < sx1; x += stepX) {
            const idx = (y * w + x) * 4;
            const r = data[idx], g = data[idx + 1], b = data[idx + 2];
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let score;
            if (mode === 'light') {
              const warmth = Math.abs((0.68 * r + 0.32 * g) - b);
              score = lum - warmth * 0.75;
            } else if (mode === 'dark') {
              const warmth = Math.max(0, (0.68 * r + 0.32 * g) - b);
              score = -lum - warmth * 0.6;
            } else {
              const dr = r - globalBg.r, dg = g - globalBg.g, db = b - globalBg.b;
              score = -(dr * dr + dg * dg + db * db);
            }
            samples.push({ score, r, g, b });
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
   * Sample interpolated background RGB from the coarse illumination field.
   */
  function sampleFieldBg(field, w, h, x, y) {
    const { gw, gh, gridR, gridG, gridB } = field;
    const fx = ((x + 0.5) / w) * gw - 0.5;
    const fy = ((y + 0.5) / h) * gh - 0.5;
    const gx0 = Math.max(0, Math.min(gw - 1, Math.floor(fx)));
    const gx1 = Math.min(gw - 1, gx0 + 1);
    const gy0 = Math.max(0, Math.min(gh - 1, Math.floor(fy)));
    const gy1 = Math.min(gh - 1, gy0 + 1);
    const wx = Math.max(0, Math.min(1, fx - gx0));
    const wy = Math.max(0, Math.min(1, fy - gy0));

    const i00 = gy0 * gw + gx0;
    const i10 = gy0 * gw + gx1;
    const i01 = gy1 * gw + gx0;
    const i11 = gy1 * gw + gx1;

    const w00 = (1 - wx) * (1 - wy);
    const w10 = wx * (1 - wy);
    const w01 = (1 - wx) * wy;
    const w11 = wx * wy;

    return {
      r: gridR[i00] * w00 + gridR[i10] * w10 + gridR[i01] * w01 + gridR[i11] * w11,
      g: gridG[i00] * w00 + gridG[i10] * w10 + gridG[i01] * w01 + gridG[i11] * w11,
      b: gridB[i00] * w00 + gridB[i10] * w10 + gridB[i01] * w01 + gridB[i11] * w11
    };
  }

  /**
   * Compute per-pixel foreground score (0..255) specialized for dried wheat kernels.
   * Strongly suppresses neutral gray metal rims/shadows and non-wheat hues (pink/blue/green),
   * while boosting warm golden/tan wheat kernels even in bright specular glare zones.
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

        const warmPx = (0.68 * r + 0.32 * g) - b;
        const warmBg = (0.68 * bgR + 0.32 * bgG) - bgB;
        const chromaWarm = Math.max(0, warmPx - warmBg);

        // Non-wheat foreign hue gate:
        // - reject magenta/pink/purple (b > g + 8) or vivid green (g > r + 10)
        // - reject neon/fluorescent yellow tape/labels (very bright R & G, near-zero B, R ~= G)
        const isNeonYellow = (r > 205 && g > 195 && b < 100 && (r - g) < 28);
        const isForeignHue = (b > g + 8) || (g > r + 10) || isNeonYellow;

        let val = 0;
        if (mode === 'light') {
          const dR = Math.max(0, bgR - r);
          const dG = Math.max(0, bgG - g);
          const dB = Math.max(0, bgB - b);
          const lumDrop = 0.25 * dR + 0.35 * dG + 0.40 * dB;

          // Combine luminance drop and strong warm-chroma response (recovers bright grains on glare)
          val = lumDrop * 0.46 + chromaWarm * 0.96;

          // Neutral gray / metallic rim suppression:
          // Real dried wheat has warmPx >= 18..90 and chromaWarm >= 10..80;
          // dark roasted kernels have very high lumDrop (> 65) with warmPx >= 8.
          // Metal pan rims and gray drop shadows have warmPx <= 12 and chromaWarm ~ 0.
          if (chromaWarm < 14 && !(lumDrop > 65 && warmPx >= 8)) {
            if (warmPx < 14) {
              const factor = Math.max(0.12, (Math.max(0, chromaWarm) / 14) * 0.35);
              val *= factor;
            } else {
              const ramp = Math.max(0.35, chromaWarm / 14);
              val *= ramp;
            }
          }
        } else if (mode === 'dark') {
          const dR = Math.max(0, r - bgR);
          const dG = Math.max(0, g - bgG);
          const dB = Math.max(0, b - bgB);
          const lumRise = 0.48 * dR + 0.38 * dG + 0.14 * dB;
          val = lumRise * 0.62 + chromaWarm * 0.72;
          if (warmPx < 10 && chromaWarm < 10) {
            val *= 0.28;
          }
        } else {
          // Mid-tone metal tray or colored mat
          const dr = r - bgR;
          const dg = g - bgG;
          const db = b - bgB;
          const colorDist = Math.sqrt(0.35 * dr * dr + 0.40 * dg * dg + 0.25 * db * db);
          const lumDrop = Math.max(0, (0.299 * bgR + 0.587 * bgG + 0.114 * bgB) - (0.299 * r + 0.587 * g + 0.114 * b));
          val = colorDist * 0.44 + chromaWarm * 0.98;
          if (chromaWarm < 14 && warmPx < 16 && !(lumDrop > 60 && warmPx >= 8)) {
            val *= 0.16;
          }
        }

        if (isForeignHue) {
          val *= 0.12;
        }

        score[pIdx] = val > 255 ? 255 : (val < 0 ? 0 : val);
      }
    }
    return score;
  }

  /**
   * Compute Otsu threshold over score map inside ROI, with a noise-floor safeguard
   * so empty/rim-only frames don't force-split low-level noise into false positives.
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
    if (total === 0) return { threshold: 36, p98: 0 };

    // Estimate 98th percentile score to detect whether genuine wheat signal exists
    let acc = 0;
    const target98 = Math.floor(total * 0.98);
    let p98 = 0;
    for (let i = 0; i < 256; i++) {
      acc += hist[i];
      if (acc >= target98) {
        p98 = i;
        break;
      }
    }

    let sumAll = 0;
    for (let i = 0; i < 256; i++) sumAll += i * hist[i];

    let sumB = 0;
    let wB = 0;
    let maxVar = -1;
    let threshold = 36;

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
    return {
      threshold: Math.max(22, Math.min(180, threshold)),
      p98
    };
  }

  /**
   * Clean binary mask:
   * 1. Remove isolated dust pixels (3x3 majority/despeckle)
   * 2. Fill interior specular/crease holes via border flood-fill
   */
  function cleanBinaryMask(mask, w, h, x0, y0, x1, y1) {
    const tmp = new Uint8Array(w * h);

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
   */
  function computeEDT(mask, w, h) {
    const INF = 1e9;
    const dist = new Float32Array(w * h);
    const maxN = Math.max(w, h);
    const f = new Float32Array(maxN);
    const d = new Float32Array(maxN);
    const v = new Int32Array(maxN);
    const z = new Float32Array(maxN + 1);

    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        f[y] = mask[y * w + x] ? INF : 0;
      }
      edt1D(f, h, d, v, z);
      for (let y = 0; y < h; y++) {
        dist[y * w + x] = d[y];
      }
    }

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
   * Fast O(N) separable sliding-window box blur on Float32Array.
   */
  function fastBoxBlur(src, w, h, radius) {
    if (radius <= 0) return src;
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);
    const win = radius * 2 + 1;

    // Horizontal pass
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let sum = 0;
      for (let k = -radius; k <= radius; k++) {
        const cx = k < 0 ? 0 : (k >= w ? w - 1 : k);
        sum += src[row + cx];
      }
      tmp[row] = sum / win;
      for (let x = 1; x < w; x++) {
        const addX = x + radius < w ? x + radius : w - 1;
        const subX = x - radius - 1 >= 0 ? x - radius - 1 : 0;
        sum += src[row + addX] - src[row + subX];
        tmp[row + x] = sum / win;
      }
    }

    // Vertical pass
    for (let x = 0; x < w; x++) {
      let sum = 0;
      for (let k = -radius; k <= radius; k++) {
        const cy = k < 0 ? 0 : (k >= h ? h - 1 : k);
        sum += tmp[cy * w + x];
      }
      out[x] = sum / win;
      for (let y = 1; y < h; y++) {
        const addY = y + radius < h ? y + radius : h - 1;
        const subY = y - radius - 1 >= 0 ? y - radius - 1 : 0;
        sum += tmp[addY * w + x] - tmp[subY * w + x];
        out[y * w + x] = sum / win;
      }
    }

    return out;
  }

  /**
   * Compute Difference-of-Boxes center-surround ridge map on the wheat score map inside foreground.
   * Using the wheat score map (instead of raw luminance) ensures BOTH pale golden and dark roasted
   * brown kernels peak strongly at their centers while inter-grain crevices drop sharply.
   */
  function computeKernelRidgeMap(score, mask, w, h, medMinorR) {
    const scoreF = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      scoreF[i] = mask[i] ? score[i] : 0;
    }

    const rIn = Math.max(1, Math.min(5, Math.round(medMinorR * 0.45)));
    const rOut = Math.max(rIn + 2, Math.min(16, Math.round(medMinorR * 1.55)));

    const inner = fastBoxBlur(scoreF, w, h, rIn);
    const outer = fastBoxBlur(scoreF, w, h, rOut);

    const ridge = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      if (!mask[i]) continue;
      const diff = inner[i] - outer[i];
      ridge[i] = diff > 0 ? diff : 0;
    }
    return ridge;
  }

  /**
   * Mild separable box blur on EDT map (masked to foreground) to suppress jitter peaks
   * along the central ridge of elongated wheat kernels.
   */
  function smoothEDT(dist, mask, w, h, radius) {
    if (radius <= 0) return dist;
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);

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
   * Sample the minimum value along the straight line between two points in a Float32Array field.
   */
  function minAlongSegment(fieldArr, w, x1, y1, x2, y2) {
    const dist = Math.hypot(x2 - x1, y2 - y1);
    const steps = Math.max(4, Math.ceil(dist * 1.5));
    let minVal = Infinity;
    for (let s = 1; s < steps; s++) {
      const t = s / steps;
      const sx = Math.round(x1 + (x2 - x1) * t);
      const sy = Math.round(y1 + (y2 - y1) * t);
      const v = fieldArr[sy * w + sx];
      if (v < minVal) minVal = v;
    }
    return minVal;
  }

  /**
   * Verify that a detected candidate point's core patch actually has dried-wheat warm chromaticity
   * (filters out lingering gray metallic rim segments, white glare spots, or pink/green debris).
   */
  function verifyWheatCandidate(data, w, h, px, py, sampleR, field, effectiveMode) {
    const rad = Math.max(2, Math.min(8, Math.round(sampleR)));
    const ix = Math.round(px);
    const iy = Math.round(py);
    const x0 = Math.max(0, ix - rad);
    const x1 = Math.min(w - 1, ix + rad);
    const y0 = Math.max(0, iy - rad);
    const y1 = Math.min(h - 1, iy + rad);

    let sumR = 0, sumG = 0, sumB = 0, cnt = 0;
    const rad2 = rad * rad;
    for (let y = y0; y <= y1; y++) {
      const dy = y - iy;
      for (let x = x0; x <= x1; x++) {
        const dx = x - ix;
        if (dx * dx + dy * dy > rad2) continue;
        const idx = (y * w + x) * 4;
        sumR += data[idx];
        sumG += data[idx + 1];
        sumB += data[idx + 2];
        cnt++;
      }
    }
    if (cnt === 0) return false;

    const mr = sumR / cnt;
    const mg = sumG / cnt;
    const mb = sumB / cnt;

    // Reject foreign hues: magenta/pink/blue, vivid green, or neon yellow tape/labels
    if (mb > mg + 8 || mg > mr + 10) return false;
    if (mr > 205 && mg > 195 && mb < 100 && (mr - mg) < 28) return false;

    const bg = sampleFieldBg(field, w, h, px, py);
    const warmPx = (0.68 * mr + 0.32 * mg) - mb;
    const warmBg = (0.68 * bg.r + 0.32 * bg.g) - bg.b;
    const chromaWarm = warmPx - warmBg;

    if (effectiveMode === 'dark') {
      // On dark backgrounds, allow slightly lower warmPx if noticeably brighter than dark surface
      const lumPx = 0.299 * mr + 0.587 * mg + 0.114 * mb;
      const lumBg = 0.299 * bg.r + 0.587 * bg.g + 0.114 * bg.b;
      if (warmPx < 10 && chromaWarm < 8 && (lumPx - lumBg) < 35) return false;
      return true;
    }

    // Light / metallic / color tray: require genuine warm golden/tan wheat signature,
    // or very dark roasted brown kernel (much darker than tray + still slightly warm)
    const lumPx = 0.299 * mr + 0.587 * mg + 0.114 * mb;
    const lumBg = 0.299 * bg.r + 0.587 * bg.g + 0.114 * bg.b;
    const isDarkRoasted = (lumBg - lumPx) > 58 && warmPx >= 8;
    if (!isDarkRoasted) {
      if (warmPx < 13 && chromaWarm < 10) return false;
      if (chromaWarm < 7 && warmPx < 18) return false;
    }

    return true;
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

    // 3. Adaptive threshold with low-signal guard
    const { threshold: otsu, p98 } = computeOtsuThreshold(score, w, x0, y0, x1, y1);
    const baseThreshold = Math.max(24, otsu * 0.94);
    const sensFactor = opts.sensitivity >= 0
      ? 1 - (opts.sensitivity / 50) * 0.45
      : 1 + (-opts.sensitivity / 50) * 0.72;
    const threshold = Math.max(18, Math.min(200, Math.round(baseThreshold * sensFactor)));

    // If the entire ROI has virtually no warm-wheat signal (e.g. empty pan rim), return empty quickly
    if (p98 < Math.max(16, threshold * 0.85)) {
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

    const mask = new Uint8Array(w * h);
    for (let y = y0; y < y1; y++) {
      let i = y * w + x0;
      for (let x = x0; x < x1; x++, i++) {
        if (score[i] >= threshold) mask[i] = 1;
      }
    }

    // 4. Despeckle & fill specular/crease holes
    cleanBinaryMask(mask, w, h, x0, y0, x1, y1);

    // 5. Connected components
    const { labels, components } = extractComponents(mask, w, h, x0, y0, x1, y1);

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

    // 6. Compute EDT & robust single-grain scale estimation (unbiased by giant dense clusters)
    const rawEdt = computeEDT(mask, w, h);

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

    // Filter out extreme dust and giant multi-grain piles when estimating single-grain area & minor radius
    const allAreas = validComps.map((c) => c.area).sort((a, b) => a - b);
    const p60Area = allAreas[Math.floor(allAreas.length * 0.60)];
    const singleCandidates = validComps.filter((c) => {
      const maxD = compMaxEdt[c.label];
      if (maxD < 2.2) return false;
      const bw = c.maxX - c.minX + 1;
      const bh = c.maxY - c.minY + 1;
      const aspect = Math.max(bw, bh) / Math.max(1, Math.min(bw, bh));
      const fill = c.area / (bw * bh);
      // Likely a single grain (oval, compact, not a giant pile or thin rim arc)
      return c.area >= Math.max(20, p60Area * 0.25) &&
             c.area <= p60Area * 2.6 &&
             aspect <= 3.6 &&
             fill >= 0.35;
    });

    const scaleSource = singleCandidates.length >= 3 ? singleCandidates : validComps;
    const scaleAreas = scaleSource.map((c) => c.area).sort((a, b) => a - b);
    const medArea = scaleAreas[Math.floor(scaleAreas.length * 0.45)];

    const scaleRadii = scaleSource.map((c) => compMaxEdt[c.label]).sort((a, b) => a - b);
    const medMinorR = Math.max(
      2.5,
      Math.min(28, scaleRadii[Math.floor(scaleRadii.length * 0.45)] || 6)
    );
    const equivR = Math.sqrt(medArea / Math.PI);

    // Light EDT smoothing preserves waist valleys between touching grains
    const smoothRadius = Math.max(1, Math.min(3, Math.round(medMinorR * 0.16)));
    const edt = smoothEDT(rawEdt, mask, w, h, smoothRadius);

    // Precompute score-based ridge map only if there is at least one dense multi-grain cluster
    const hasDenseCluster = validComps.some((c) => c.area > medArea * 3.2);
    const ridgeMap = hasDenseCluster ? computeKernelRidgeMap(score, mask, w, h, medMinorR) : null;

    // Size filter based on user slider minSizeRatio (5..80 % of median grain area)
    const minAreaPx = Math.max(16, Math.round(medArea * (opts.minSizeRatio / 100)));

    // Splitting parameters controlled by splitStrength (0..100, default 55)
    // Physically, two touching grains are separated by at least ~1 minor diameter (~1.7..2.0 * medMinorR).
    const splitNorm = Math.max(0, Math.min(100, opts.splitStrength)) / 100;
    const clusterAreaFactor = 1.56 - splitNorm * 0.36;         // 1.56 down to 1.20 (at 55 => 1.36)
    const minPeakDist = Math.max(
      medMinorR * (1.92 - splitNorm * 0.60),                   // at 55 => 1.59R
      equivR * (1.20 - splitNorm * 0.36)                       // at 55 => 1.00 equivR
    );
    const densePeakDist = Math.max(
      medMinorR * (1.78 - splitNorm * 0.52),                   // at 55 => 1.49R
      equivR * (1.12 - splitNorm * 0.32)                       // at 55 => 0.94 equivR
    );
    const valleyThreshold = 0.74 + splitNorm * 0.21;
    const minPeakHeight = Math.max(2.0, medMinorR * (0.54 - splitNorm * 0.16));
    const localMaxWin = Math.max(2, Math.min(5, Math.round(medMinorR * 0.35)));

    const rawPoints = [];
    const diag = Math.hypot(w, h);

    for (let ci = 0; ci < validComps.length; ci++) {
      const comp = validComps[ci];
      if (comp.area < minAreaPx) continue;

      const bboxSpan = Math.hypot(comp.maxX - comp.minX, comp.maxY - comp.minY);
      const isPotentialCluster = splitNorm > 0.05 && (
        comp.area > medArea * clusterAreaFactor ||
        (comp.area > medArea * 1.28 && bboxSpan > medMinorR * 5.2)
      );

      if (!isPotentialCluster) {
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
        rawPoints.push({
          px,
          py,
          rPx: Math.max(2.5, bestD),
          cluster: false
        });
        continue;
      }

      // Decide whether this is a dense multi-grain pile (use Hybrid EDT + Score-Ridge)
      // or a simple 2-3 grain cluster (use pure EDT).
      const isDensePile = ridgeMap && comp.area > medArea * 3.2;

      let seedField = edt;
      let peakFloor = minPeakHeight;
      let effMinDist = minPeakDist;

      if (isDensePile) {
        let maxE = 1e-3, maxR = 1e-3;
        for (let y = comp.minY; y <= comp.maxY; y++) {
          const row = y * w;
          for (let x = comp.minX; x <= comp.maxX; x++) {
            const idx = row + x;
            if (labels[idx] !== comp.label) continue;
            if (edt[idx] > maxE) maxE = edt[idx];
            if (ridgeMap[idx] > maxR) maxR = ridgeMap[idx];
          }
        }
        const edtScale = Math.max(medMinorR * 1.4, Math.min(maxE, medMinorR * 2.2));
        const ridgeScale = Math.max(10, maxR * 0.85);

        const hybrid = new Float32Array(w * h);
        for (let y = comp.minY; y <= comp.maxY; y++) {
          const row = y * w;
          for (let x = comp.minX; x <= comp.maxX; x++) {
            const idx = row + x;
            if (labels[idx] !== comp.label) continue;
            if (edt[idx] < minPeakHeight * 0.78) continue;
            const nEdt = Math.min(1.0, edt[idx] / edtScale);
            const nRidge = Math.min(1.15, ridgeMap[idx] / ridgeScale);
            hybrid[idx] = 0.66 * nEdt + 0.34 * nRidge;
          }
        }
        seedField = hybrid;
        peakFloor = 0.32 - splitNorm * 0.08; // ~0.276 at default split=55
        effMinDist = densePeakDist;
      }

      // Find local maxima inside this component
      const candidates = [];
      for (let y = comp.minY; y <= comp.maxY; y++) {
        const row = y * w;
        for (let x = comp.minX; x <= comp.maxX; x++) {
          const idx = row + x;
          if (labels[idx] !== comp.label) continue;
          const val = seedField[idx];
          if (val < peakFloor) continue;

          let isMax = true;
          const wy0 = Math.max(comp.minY, y - localMaxWin);
          const wy1 = Math.min(comp.maxY, y + localMaxWin);
          const wx0 = Math.max(comp.minX, x - localMaxWin);
          const wx1 = Math.min(comp.maxX, x + localMaxWin);

          for (let ny = wy0; ny <= wy1 && isMax; ny++) {
            const nrow = ny * w;
            for (let nx = wx0; nx <= wx1; nx++) {
              if (nx === x && ny === y) continue;
              const nval = seedField[nrow + nx];
              if (nval > val || (nval === val && (ny < y || (ny === y && nx < x)))) {
                isMax = false;
                break;
              }
            }
          }
          if (isMax) {
            candidates.push({ x, y, d: val, edtD: edt[idx] });
          }
        }
      }

      candidates.sort((a, b) => b.d - a.d);

      const accepted = [];
      for (let k = 0; k < candidates.length; k++) {
        const cand = candidates[k];
        let keep = true;
        for (let a = 0; a < accepted.length; a++) {
          const prev = accepted[a];
          const dist = Math.hypot(cand.x - prev.x, cand.y - prev.y);
          if (dist < effMinDist) {
            keep = false;
            break;
          }
          const valley = minAlongSegment(seedField, w, cand.x, cand.y, prev.x, prev.y);
          const minH = Math.min(cand.d, prev.d);
          const ratio = minH > 0 ? valley / minH : 1;
          const maxMergeSpan = isDensePile ? medMinorR * 2.5 : medMinorR * 3.3;
          if (ratio > valleyThreshold && dist < maxMergeSpan) {
            keep = false;
            break;
          }
        }
        if (keep) {
          accepted.push(cand);
        }
      }

      if (accepted.length === 0) {
        rawPoints.push({
          px: comp.cx,
          py: comp.cy,
          rPx: medMinorR,
          cluster: false
        });
      } else {
        const isCluster = accepted.length > 1;
        for (let a = 0; a < accepted.length; a++) {
          const p = accepted[a];
          rawPoints.push({
            px: p.x,
            py: p.y,
            rPx: Math.max(2.5, Math.min(medMinorR * 1.35, p.edtD)),
            cluster: isCluster
          });
        }
      }
    }

    // 8. Post-peak chromatic verification to eliminate any residual gray rim/foreign-color FPs
    const points = [];
    const sampleR = Math.max(2, medMinorR * 0.65);
    for (let i = 0; i < rawPoints.length; i++) {
      const rp = rawPoints[i];
      if (!verifyWheatCandidate(data, w, h, rp.px, rp.py, sampleR, field, effectiveMode)) {
        continue;
      }
      points.push({
        id: 0,
        x: rp.px / w,
        y: rp.py / h,
        r: rp.rPx / diag,
        source: 'auto',
        cluster: rp.cluster
      });
    }

    // Sort cleanly top-to-bottom in reading bands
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
