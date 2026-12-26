/**
 * Dried Wheat Grain Detection Engine v3.0 (Pure JS, Offline-First)
 *
 * High-Resolution Content-Aware Tiled Pipeline:
 * 1. Fast coarse global pre-scan (640px) -> foreground projection, background mode & global grain scale
 * 2. Content-aware blank-seam splitting -> chooses tile cut lines along zero/minimum foreground valleys
 * 3. High-resolution per-tile detection (1:1 native pixels up to 960px per tile) with overlap padding:
 *    - Local illumination flattening (eliminates pan glare vs shadow drift)
 *    - Dried wheat warm-chroma + dark-roasted scoring (suppresses neutral gray rims & foreign hues)
 *    - Exact 2D EDT + score-based DoG ridge hybrid splitting for touching clusters
 *    - Post-peak chromatic verification
 * 4. Strict core-ownership filtering (each grain near a seam is kept ONCE by its owning tile)
 * 5. Cross-seam micro-distance deduplication
 */

(function (global) {
  'use strict';

  const DEFAULT_OPTIONS = {
    bgMode: 'auto',          // 'auto' | 'light' | 'dark'
    sensitivity: 0,          // -50..50 (higher detects fainter grains)
    splitStrength: 55,       // 0..100 (higher splits touching grains more aggressively)
    minSizeRatio: 28,        // 5..80 (% of median single grain area)
    roi: null,               // { x, y, w, h } normalized 0..1 or null for full image
    enableTiling: true       // automatically use high-res content-aware tiling for large photos
  };

  /**
   * Crop a pixel rectangle from full ImageData and downsample only if larger than maxDim.
   */
  function cropAndDownsample(imageData, sx0, sy0, sx1, sy1, maxDim) {
    const { width: srcW, height: srcH, data } = imageData;
    const cx0 = Math.max(0, Math.min(srcW - 1, Math.floor(sx0)));
    const cy0 = Math.max(0, Math.min(srcH - 1, Math.floor(sy0)));
    const cx1 = Math.max(cx0 + 1, Math.min(srcW, Math.ceil(sx1)));
    const cy1 = Math.max(cy0 + 1, Math.min(srcH, Math.ceil(sy1)));
    const cw = cx1 - cx0;
    const ch = cy1 - cy0;

    const scale = Math.min(1, maxDim / Math.max(cw, ch));
    const nw = Math.max(1, Math.round(cw * scale));
    const nh = Math.max(1, Math.round(ch * scale));
    const out = new Uint8ClampedArray(nw * nh * 4);

    if (nw === cw && nh === ch) {
      // Exact 1:1 native pixel copy
      for (let y = 0; y < nh; y++) {
        const srcOff = ((cy0 + y) * srcW + cx0) * 4;
        const dstOff = y * nw * 4;
        out.set(data.subarray(srcOff, srcOff + nw * 4), dstOff);
      }
      return { width: nw, height: nh, data: out, scale: 1, srcX0: cx0, srcY0: cy0, srcW: cw, srcH: ch };
    }

    const rx = cw / nw;
    const ry = ch / nh;
    for (let y = 0; y < nh; y++) {
      const py0 = cy0 + Math.floor(y * ry);
      const py1 = Math.min(cy1, Math.max(py0 + 1, cy0 + Math.ceil((y + 1) * ry)));
      for (let x = 0; x < nw; x++) {
        const px0 = cx0 + Math.floor(x * rx);
        const px1 = Math.min(cx1, Math.max(px0 + 1, cx0 + Math.ceil((x + 1) * rx)));
        let r = 0, g = 0, b = 0, count = 0;
        for (let py = py0; py < py1; py++) {
          let idx = (py * srcW + px0) * 4;
          for (let px = px0; px < px1; px++) {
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
    return { width: nw, height: nh, data: out, scale, srcX0: cx0, srcY0: cy0, srcW: cw, srcH: ch };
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
   * Build a coarse local background field (gridW x gridH) using extreme-percentile cell sampling.
   */
  function buildIlluminationField(data, w, h, mode, globalBg, gridRes) {
    const gw = gridRes || 24;
    const gh = Math.max(10, Math.round(gw * (h / w)));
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

        const isNeonYellow = (r > 205 && g > 195 && b < 100 && (r - g) < 28);
        const isForeignHue = (b > g + 8) || (g > r + 10) || isNeonYellow;

        let val = 0;
        if (mode === 'light') {
          const dR = Math.max(0, bgR - r);
          const dG = Math.max(0, bgG - g);
          const dB = Math.max(0, bgB - b);
          const lumDrop = 0.25 * dR + 0.35 * dG + 0.40 * dB;
          val = lumDrop * 0.46 + chromaWarm * 0.96;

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
   * Compute Otsu threshold over score map inside ROI, with a noise-floor safeguard.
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
   * Clean binary mask: 3x3 despeckle + border flood-fill hole filling.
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

  function fastBoxBlur(src, w, h, radius) {
    if (radius <= 0) return src;
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);
    const win = radius * 2 + 1;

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

  function computeKernelRidgeMap(score, mask, w, h, medMinorR) {
    const scoreF = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      scoreF[i] = mask[i] ? score[i] : 0;
    }

    const rIn = Math.max(1, Math.min(6, Math.round(medMinorR * 0.45)));
    const rOut = Math.max(rIn + 2, Math.min(20, Math.round(medMinorR * 1.55)));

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

  function verifyWheatCandidate(data, w, h, px, py, sampleR, field, effectiveMode) {
    const rad = Math.max(2, Math.min(10, Math.round(sampleR)));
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

    if (mb > mg + 8 || mg > mr + 10) return false;
    if (mr > 205 && mg > 195 && mb < 100 && (mr - mg) < 28) return false;

    const bg = sampleFieldBg(field, w, h, px, py);
    const warmPx = (0.68 * mr + 0.32 * mg) - mb;
    const warmBg = (0.68 * bg.r + 0.32 * bg.g) - bg.b;
    const chromaWarm = warmPx - warmBg;

    if (effectiveMode === 'dark') {
      const lumPx = 0.299 * mr + 0.587 * mg + 0.114 * mb;
      const lumBg = 0.299 * bg.r + 0.587 * bg.g + 0.114 * bg.b;
      if (warmPx < 10 && chromaWarm < 8 && (lumPx - lumBg) < 35) return false;
      return true;
    }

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
   * Estimate single-grain median area and minor radius from components, ignoring giant piles & thin arcs.
   */
  function estimateSingleGrainScale(validComps, compMaxEdt) {
    const allAreas = validComps.map((c) => c.area).sort((a, b) => a - b);
    const p60Area = allAreas[Math.floor(allAreas.length * 0.60)];
    const singleCandidates = validComps.filter((c) => {
      const maxD = compMaxEdt[c.label];
      if (maxD < 2.2) return false;
      const bw = c.maxX - c.minX + 1;
      const bh = c.maxY - c.minY + 1;
      const aspect = Math.max(bw, bh) / Math.max(1, Math.min(bw, bh));
      const fill = c.area / (bw * bh);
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
      Math.min(48, scaleRadii[Math.floor(scaleRadii.length * 0.45)] || 6)
    );
    return { medArea, medMinorR, equivR: Math.sqrt(medArea / Math.PI) };
  }

  /**
   * Core single-buffer detector (used for both standalone frames and high-res tiles).
   * Optional `prior` anchors bgMode, threshold, and grain scale when running on a sparse tile.
   */
  function detectOnBuffer(data, w, h, x0, y0, x1, y1, opts, prior) {
    const localBg = estimateBackgroundColor(data, w, h, x0, y0, x1, y1);
    const effectiveMode = prior ? prior.effectiveMode : (
      opts.bgMode !== 'auto' ? opts.bgMode : (
        localBg.lum >= 145 ? 'light' : (localBg.lum <= 95 ? 'dark' : 'color')
      )
    );

    const gridRes = prior ? 16 : 24;
    const field = buildIlluminationField(data, w, h, effectiveMode, localBg, gridRes);
    const score = computeWheatScoreMap(data, w, h, x0, y0, x1, y1, effectiveMode, field);

    const { threshold: localOtsu, p98 } = computeOtsuThreshold(score, w, x0, y0, x1, y1);
    // Anchor tile threshold gently with global Otsu so sparse tiles with 2 grains don't drift
    const effOtsu = prior
      ? Math.round(localOtsu * 0.55 + prior.otsu * 0.45)
      : localOtsu;

    const baseThreshold = Math.max(24, effOtsu * 0.94);
    const sensFactor = opts.sensitivity >= 0
      ? 1 - (opts.sensitivity / 50) * 0.45
      : 1 + (-opts.sensitivity / 50) * 0.72;
    const threshold = Math.max(18, Math.min(200, Math.round(baseThreshold * sensFactor)));

    // Only apply the p98 empty-frame guard on full-frame scans;
    // sparse tiles with 1-3 grains occupy <0.5% of pixels so p98 stays in background.
    if (!prior && p98 < Math.max(16, threshold * 0.82)) {
      return {
        points: [],
        mask: null,
        otsu: effOtsu,
        threshold,
        effectiveMode,
        medArea: 0,
        medMinorR: 6,
        equivR: 8
      };
    }

    const mask = new Uint8Array(w * h);
    for (let y = y0; y < y1; y++) {
      let i = y * w + x0;
      for (let x = x0; x < x1; x++, i++) {
        if (score[i] >= threshold) mask[i] = 1;
      }
    }

    cleanBinaryMask(mask, w, h, x0, y0, x1, y1);
    const { labels, components } = extractComponents(mask, w, h, x0, y0, x1, y1);

    const minSpeck = prior ? Math.max(16, Math.round(prior.expectedMedAreaPx * 0.10)) : 16;
    const validComps = components.filter((c) => c.area >= minSpeck);
    if (validComps.length === 0) {
      return {
        points: [],
        mask,
        otsu: effOtsu,
        threshold,
        effectiveMode,
        medArea: prior ? prior.expectedMedAreaPx : 0,
        medMinorR: prior ? prior.expectedMedMinorRPx : 6,
        equivR: prior ? Math.sqrt(prior.expectedMedAreaPx / Math.PI) : 8
      };
    }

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

    let { medArea, medMinorR, equivR } = estimateSingleGrainScale(validComps, compMaxEdt);
    // When running on a tile with few isolated grains, blend with global reference scale
    if (prior && prior.expectedMedAreaPx > 0) {
      if (validComps.length < 8) {
        medArea = prior.expectedMedAreaPx;
        medMinorR = prior.expectedMedMinorRPx;
      } else {
        medArea = Math.max(prior.expectedMedAreaPx * 0.65, Math.min(prior.expectedMedAreaPx * 1.45, medArea * 0.65 + prior.expectedMedAreaPx * 0.35));
        medMinorR = Math.max(prior.expectedMedMinorRPx * 0.70, Math.min(prior.expectedMedMinorRPx * 1.35, medMinorR * 0.65 + prior.expectedMedMinorRPx * 0.35));
      }
      equivR = Math.sqrt(medArea / Math.PI);
    }

    const smoothRadius = Math.max(1, Math.min(4, Math.round(medMinorR * 0.16)));
    const edt = smoothEDT(rawEdt, mask, w, h, smoothRadius);

    const hasDenseCluster = validComps.some((c) => c.area > medArea * 2.8);
    const ridgeMap = hasDenseCluster ? computeKernelRidgeMap(score, mask, w, h, medMinorR) : null;

    const minAreaPx = Math.max(16, Math.round(medArea * (opts.minSizeRatio / 100)));

    const splitNorm = Math.max(0, Math.min(100, opts.splitStrength)) / 100;
    const clusterAreaFactor = 1.54 - splitNorm * 0.36;
    const minPeakDist = Math.max(
      medMinorR * (1.88 - splitNorm * 0.60),
      equivR * (1.18 - splitNorm * 0.36)
    );
    const densePeakDist = Math.max(
      medMinorR * (1.74 - splitNorm * 0.52),
      equivR * (1.10 - splitNorm * 0.32)
    );
    const valleyThreshold = 0.75 + splitNorm * 0.21;
    const minPeakHeight = Math.max(2.0, medMinorR * (0.52 - splitNorm * 0.16));
    const localMaxWin = Math.max(2, Math.min(6, Math.round(medMinorR * 0.34)));

    const rawPoints = [];

    for (let ci = 0; ci < validComps.length; ci++) {
      const comp = validComps[ci];
      if (comp.area < minAreaPx) continue;

      const bboxSpan = Math.hypot(comp.maxX - comp.minX, comp.maxY - comp.minY);
      const isPotentialCluster = splitNorm > 0.05 && (
        comp.area > medArea * clusterAreaFactor ||
        (comp.area > medArea * 1.25 && bboxSpan > medMinorR * 5.0)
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
        rawPoints.push({
          px: bestX * 0.65 + comp.cx * 0.35,
          py: bestY * 0.65 + comp.cy * 0.35,
          rPx: Math.max(2.5, bestD),
          cluster: false
        });
        continue;
      }

      const isDensePile = ridgeMap && comp.area > medArea * 2.8;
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
            if (edt[idx] < minPeakHeight * 0.76) continue;
            const nEdt = Math.min(1.0, edt[idx] / edtScale);
            const nRidge = Math.min(1.15, ridgeMap[idx] / ridgeScale);
            hybrid[idx] = 0.64 * nEdt + 0.36 * nRidge;
          }
        }
        seedField = hybrid;
        peakFloor = 0.30 - splitNorm * 0.08;
        effMinDist = densePeakDist;
      }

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
          const maxMergeSpan = isDensePile ? medMinorR * 2.4 : medMinorR * 3.1;
          if (ratio > valleyThreshold && dist < maxMergeSpan) {
            keep = false;
            break;
          }
        }
        if (keep) {
          accepted.push(cand);
        }
      }

      // Area-guided coverage refinement for under-split touching clusters:
      // If a cluster's foreground area clearly holds more grains than peaks found so far,
      // iteratively place additional peaks on the highest-scoring uncovered interior pixel.
      const expectedByArea = Math.floor(comp.area / (medArea * (1.22 - splitNorm * 0.24)));
      if (splitNorm > 0.15 && accepted.length > 0 && accepted.length < expectedByArea) {
        const refillMinDist = Math.max(medMinorR * 1.32, equivR * 0.86);
        const maxExtra = Math.min(expectedByArea - accepted.length, 16);
        for (let ex = 0; ex < maxExtra; ex++) {
          let bestX = -1, bestY = -1, bestVal = -1, bestEdt = 0;
          for (let y = comp.minY; y <= comp.maxY; y++) {
            const row = y * w;
            for (let x = comp.minX; x <= comp.maxX; x++) {
              const idx = row + x;
              if (labels[idx] !== comp.label) continue;
              const eVal = edt[idx];
              if (eVal < minPeakHeight * 0.72) continue;

              // Must be far enough from every already-accepted peak
              let farEnough = true;
              for (let a = 0; a < accepted.length; a++) {
                if (Math.hypot(x - accepted[a].x, y - accepted[a].y) < refillMinDist) {
                  farEnough = false;
                  break;
                }
              }
              if (!farEnough) continue;

              const v = eVal * 0.65 + (score[idx] / 255) * medMinorR * 0.55;
              if (v > bestVal) {
                bestVal = v;
                bestX = x;
                bestY = y;
                bestEdt = eVal;
              }
            }
          }
          if (bestX < 0) break;
          accepted.push({ x: bestX, y: bestY, d: bestVal, edtD: bestEdt });
        }
      }

      if (accepted.length === 0) {
        rawPoints.push({ px: comp.cx, py: comp.cy, rPx: medMinorR, cluster: false });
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

    const verified = [];
    const sampleR = Math.max(2, medMinorR * 0.65);
    for (let i = 0; i < rawPoints.length; i++) {
      const rp = rawPoints[i];
      if (!verifyWheatCandidate(data, w, h, rp.px, rp.py, sampleR, field, effectiveMode)) {
        continue;
      }
      verified.push(rp);
    }

    return {
      points: verified,
      mask,
      otsu: effOtsu,
      threshold,
      effectiveMode,
      medArea,
      medMinorR,
      equivR
    };
  }

  /**
   * Find content-aware cut coordinates along a 1D foreground projection array.
   * Prefers wide zero-density blank gaps; falls back to minimum-density valleys near uniform cuts.
   */
  function findContentAwareCuts(proj, startIdx, endIdx, numTiles) {
    const span = endIdx - startIdx;
    if (numTiles <= 1 || span < 20) return [startIdx, endIdx];

    // Smooth projection slightly so 1px dust doesn't mask a clean gap
    const smooth = new Float32Array(span);
    for (let i = 0; i < span; i++) {
      let s = 0, c = 0;
      for (let d = -2; d <= 2; d++) {
        const j = i + d;
        if (j >= 0 && j < span) { s += proj[startIdx + j]; c++; }
      }
      smooth[i] = s / c;
    }

    const cuts = [startIdx];
    const searchHalf = Math.max(4, Math.floor((span / numTiles) * 0.32));

    for (let t = 1; t < numTiles; t++) {
      const ideal = Math.round((t * span) / numTiles);
      const lo = Math.max(cuts[cuts.length - 1] - startIdx + Math.floor(span / (numTiles * 2.5)), ideal - searchHalf);
      const hi = Math.min(span - Math.floor(span / (numTiles * 2.5)), ideal + searchHalf);

      let bestIdx = ideal;
      let bestCost = Infinity;

      for (let i = lo; i <= hi; i++) {
        // Penalize cutting through foreground heavily; gentle tie-break toward ideal position
        const distPenalty = Math.abs(i - ideal) * 0.04;
        const cost = smooth[i] + distPenalty;
        if (cost < bestCost) {
          bestCost = cost;
          bestIdx = i;
        }
      }
      cuts.push(startIdx + bestIdx);
    }
    cuts.push(endIdx);
    return cuts;
  }

  /**
   * Deduplicate rare boundary-straddling points across tile seams.
   */
  function deduplicateBoundaryPoints(points, minDistNorm, imgW, imgH) {
    if (points.length <= 1) return points;
    const diag = Math.hypot(imgW, imgH);
    const minDistPx = minDistNorm * diag;
    const kept = [];

    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      const px = p.x * imgW;
      const py = p.y * imgH;
      let dup = false;
      for (let j = 0; j < kept.length; j++) {
        const q = kept[j];
        if (Math.hypot(px - q.x * imgW, py - q.y * imgH) < minDistPx) {
          dup = true;
          break;
        }
      }
      if (!dup) kept.push(p);
    }
    return kept;
  }

  /**
   * Main detection entry point.
   */
  function detectWheatGrains(imageData, userOptions) {
    const t0 = performance.now();
    const opts = Object.assign({}, DEFAULT_OPTIONS, userOptions || {});
    const fullW = imageData.width;
    const fullH = imageData.height;
    const fullDiag = Math.hypot(fullW, fullH);

    const roi = opts.roi || { x: 0, y: 0, w: 1, h: 1 };
    const roiPxX0 = Math.max(0, Math.min(fullW - 2, Math.floor(roi.x * fullW)));
    const roiPxY0 = Math.max(0, Math.min(fullH - 2, Math.floor(roi.y * fullH)));
    const roiPxX1 = Math.max(roiPxX0 + 2, Math.min(fullW, Math.ceil((roi.x + roi.w) * fullW)));
    const roiPxY1 = Math.max(roiPxY0 + 2, Math.min(fullH, Math.ceil((roi.y + roi.h) * fullH)));
    const roiPxW = roiPxX1 - roiPxX0;
    const roiPxH = roiPxY1 - roiPxY0;

    // Decide whether high-resolution tiling will give a meaningful detail boost
    const useTiling = opts.enableTiling && Math.max(roiPxW, roiPxH) > 960;

    if (!useTiling) {
      // Direct single-pass high-res path (image already fits within 960px)
      const ds = cropAndDownsample(imageData, 0, 0, fullW, fullH, 960);
      const x0 = Math.max(0, Math.min(ds.width - 2, Math.floor(roi.x * ds.width)));
      const y0 = Math.max(0, Math.min(ds.height - 2, Math.floor(roi.y * ds.height)));
      const x1 = Math.max(x0 + 2, Math.min(ds.width, Math.ceil((roi.x + roi.w) * ds.width)));
      const y1 = Math.max(y0 + 2, Math.min(ds.height, Math.ceil((roi.y + roi.h) * ds.height)));

      const res = detectOnBuffer(ds.data, ds.width, ds.height, x0, y0, x1, y1, opts, null);
      const dsDiag = Math.hypot(ds.width, ds.height);
      const points = res.points.map((p) => ({
        id: 0,
        x: p.px / ds.width,
        y: p.py / ds.height,
        r: p.rPx / dsDiag,
        source: 'auto',
        cluster: p.cluster
      }));

      const bandH = Math.max(0.025, (res.equivR * 2.2) / ds.height);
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
          detectedBgMode: res.effectiveMode,
          otsuThreshold: res.otsu,
          usedThreshold: res.threshold,
          medianGrainAreaPx: res.medArea,
          medianGrainRadiusNorm: res.equivR / dsDiag,
          elapsedMs: Math.round(performance.now() - t0),
          workWidth: ds.width,
          workHeight: ds.height,
          tiledMode: false,
          tileGrid: { xCuts: [roi.x, roi.x + roi.w], yCuts: [roi.y, roi.y + roi.h] }
        }
      };
    }

    // ==================== High-Resolution Content-Aware Tiled Path ====================

    // 1. Fast coarse pre-scan (640px) over full image to extract foreground mask & global scale prior
    const coarse = cropAndDownsample(imageData, 0, 0, fullW, fullH, 640);
    const cx0 = Math.max(0, Math.min(coarse.width - 2, Math.floor(roi.x * coarse.width)));
    const cy0 = Math.max(0, Math.min(coarse.height - 2, Math.floor(roi.y * coarse.height)));
    const cx1 = Math.max(cx0 + 2, Math.min(coarse.width, Math.ceil((roi.x + roi.w) * coarse.width)));
    const cy1 = Math.max(cy0 + 2, Math.min(coarse.height, Math.ceil((roi.y + roi.h) * coarse.height)));

    const pre = detectOnBuffer(coarse.data, coarse.width, coarse.height, cx0, cy0, cx1, cy1, opts, null);
    if (!pre.mask || pre.points.length === 0) {
      return {
        points: [],
        meta: {
          detectedBgMode: pre.effectiveMode,
          otsuThreshold: pre.otsu,
          usedThreshold: pre.threshold,
          medianGrainAreaPx: 0,
          medianGrainRadiusNorm: 0.012,
          elapsedMs: Math.round(performance.now() - t0),
          workWidth: roiPxW,
          workHeight: roiPxH,
          tiledMode: true,
          tileGrid: { xCuts: [roi.x, roi.x + roi.w], yCuts: [roi.y, roi.y + roi.h] }
        }
      };
    }

    // Compute 1D foreground projections inside coarse ROI for content-aware blank-seam cuts
    const colProj = new Float32Array(coarse.width);
    const rowProj = new Float32Array(coarse.height);
    for (let y = cy0; y < cy1; y++) {
      const row = y * coarse.width;
      for (let x = cx0; x < cx1; x++) {
        if (pre.mask[row + x]) {
          colProj[x]++;
          rowProj[y]++;
        }
      }
    }

    // Choose tile grid (respecting user tileDensity '2'|'3'|'4' or auto)
    const manualGrid = parseInt(opts.tileDensity, 10);
    const cols = (manualGrid >= 2 && manualGrid <= 4) ? manualGrid : Math.max(2, Math.min(4, Math.round(roiPxW / 640)));
    const rows = (manualGrid >= 2 && manualGrid <= 4) ? manualGrid : Math.max(2, Math.min(4, Math.round(roiPxH / 640)));

    const coarseXCuts = findContentAwareCuts(colProj, cx0, cx1, cols);
    const coarseYCuts = findContentAwareCuts(rowProj, cy0, cy1, rows);

    // Map cuts to normalized 0..1 coordinates (snapping outer bounds exactly to ROI)
    const xCutsNorm = coarseXCuts.map((c, idx) =>
      idx === 0 ? roi.x : (idx === coarseXCuts.length - 1 ? roi.x + roi.w : c / coarse.width)
    );
    const yCutsNorm = coarseYCuts.map((c, idx) =>
      idx === 0 ? roi.y : (idx === coarseYCuts.length - 1 ? roi.y + roi.h : c / coarse.height)
    );

    // Global scale prior in native full-image pixel units
    const scaleToFull = 1 / coarse.scale;
    const globalMedMinorRFull = pre.medMinorR * scaleToFull;
    const globalMedAreaFull = pre.medArea * scaleToFull * scaleToFull;
    const padPx = Math.max(44, Math.round(globalMedMinorRFull * 5.2));

    const mergedPoints = [];
    let tilesProcessed = 0;

    for (let r = 0; r < rows; r++) {
      const coreY0Norm = yCutsNorm[r];
      const coreY1Norm = yCutsNorm[r + 1];
      const coreY0Px = coreY0Norm * fullH;
      const coreY1Px = coreY1Norm * fullH;
      const isLastRow = (r === rows - 1);

      for (let c = 0; c < cols; c++) {
        const coreX0Norm = xCutsNorm[c];
        const coreX1Norm = xCutsNorm[c + 1];
        const coreX0Px = coreX0Norm * fullW;
        const coreX1Px = coreX1Norm * fullW;
        const isLastCol = (c === cols - 1);

        // Quick skip if coarse mask has zero foreground pixels in this tile (including small margin)
        const mX0 = Math.max(cx0, coarseXCuts[c] - 4);
        const mX1 = Math.min(cx1, coarseXCuts[c + 1] + 4);
        const mY0 = Math.max(cy0, coarseYCuts[r] - 4);
        const mY1 = Math.min(cy1, coarseYCuts[r + 1] + 4);
        let fgCount = 0;
        for (let y = mY0; y < mY1 && fgCount < 8; y++) {
          const rowOff = y * coarse.width;
          for (let x = mX0; x < mX1; x++) {
            if (pre.mask[rowOff + x]) { fgCount++; if (fgCount >= 8) break; }
          }
        }
        if (fgCount < 8) continue;

        // Crop tile with overlap padding (clamped within ROI so outside debris never bleeds in)
        const cropX0 = Math.max(roiPxX0, Math.floor(coreX0Px - padPx));
        const cropY0 = Math.max(roiPxY0, Math.floor(coreY0Px - padPx));
        const cropX1 = Math.min(roiPxX1, Math.ceil(coreX1Px + padPx));
        const cropY1 = Math.min(roiPxY1, Math.ceil(coreY1Px + padPx));

        // Keep native 1:1 pixels up to 960px per tile
        const tileBuf = cropAndDownsample(imageData, cropX0, cropY0, cropX1, cropY1, 960);
        const prior = {
          effectiveMode: pre.effectiveMode,
          otsu: pre.otsu,
          expectedMedAreaPx: globalMedAreaFull * tileBuf.scale * tileBuf.scale,
          expectedMedMinorRPx: globalMedMinorRFull * tileBuf.scale
        };

        const tileRes = detectOnBuffer(
          tileBuf.data, tileBuf.width, tileBuf.height,
          0, 0, tileBuf.width, tileBuf.height,
          opts, prior
        );
        tilesProcessed++;

        // Strict Core Ownership: keep ONLY points whose center falls inside this tile's core box!
        for (let i = 0; i < tileRes.points.length; i++) {
          const tp = tileRes.points[i];
          const fullPxX = tileBuf.srcX0 + (tp.px / tileBuf.width) * tileBuf.srcW;
          const fullPxY = tileBuf.srcY0 + (tp.py / tileBuf.height) * tileBuf.srcH;
          const nx = fullPxX / fullW;
          const ny = fullPxY / fullH;

          const inX = nx >= coreX0Norm && (isLastCol ? nx <= coreX1Norm : nx < coreX1Norm);
          const inY = ny >= coreY0Norm && (isLastRow ? ny <= coreY1Norm : ny < coreY1Norm);
          if (!inX || !inY) continue;

          mergedPoints.push({
            id: 0,
            x: nx,
            y: ny,
            r: (tp.rPx / tileBuf.scale) / fullDiag,
            source: 'auto',
            cluster: tp.cluster
          });
        }
      }
    }

    // 4. Micro-distance deduplication across tile seams (prevents double-counting seam-straddling grains)
    const minSeamDistNorm = (globalMedMinorRFull * 1.15) / fullDiag;
    const points = deduplicateBoundaryPoints(mergedPoints, minSeamDistNorm, fullW, fullH);

    // Sort cleanly top-to-bottom in reading bands
    const equivRFull = Math.sqrt(globalMedAreaFull / Math.PI);
    const bandH = Math.max(0.025, (equivRFull * 2.2) / fullH);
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
        detectedBgMode: pre.effectiveMode,
        otsuThreshold: pre.otsu,
        usedThreshold: pre.threshold,
        medianGrainAreaPx: Math.round(globalMedAreaFull),
        medianGrainRadiusNorm: equivRFull / fullDiag,
        elapsedMs: Math.round(performance.now() - t0),
        workWidth: roiPxW,
        workHeight: roiPxH,
        tiledMode: true,
        tilesProcessed,
        tileGrid: { xCuts: xCutsNorm, yCuts: yCutsNorm }
      }
    };
  }

  global.WheatDetector = {
    detectWheatGrains,
    DEFAULT_OPTIONS
  };
})(typeof window !== 'undefined' ? window : globalThis);
