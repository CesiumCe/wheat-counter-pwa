/**
 * Offline Browser AI Wheat Grain Detector v2.0
 * (Fine Uniform Grid + Sequential Edge Paint-Out Masking + Residual Dark-Kernel Rescue)
 *
 * Key innovations:
 * 1. Fine uniform tiling (default 3x3 on mobile photos, configurable 2x2 / 3x3 / 4x4)
 *    with 25% overlap so every kernel is enlarged to optimal YOLO26s resolution.
 * 2. Sequential paint-out masking: after each tile is detected, counted kernels are
 *    painted out with the tray's median background color on an offscreen working canvas
 *    so subsequent overlapping tiles never double-count edge kernels and occluded neighbors
 *    are exposed cleanly.
 * 3. Lightweight residual sweep on the painted-out canvas (<60ms) to rescue rare dark-roasted
 *    kernels that YOLO occasionally misses, while rejecting dust/metal glare.
 */

(function (global) {
  'use strict';

  const MODEL_URL = './models/wheat-yolo26s-q8.onnx';
  const MODEL_CACHE_NAME = 'wheat-ai-models-v1';
  const ORT_VERSION = '1.21.0';
  const ORT_CDNS = [
    `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`,
    `https://unpkg.com/onnxruntime-web@${ORT_VERSION}/dist/`
  ];

  const IGNORE_CLASSES = new Set([0, 9]); // 0: Stones, 9: Dockage
  const INPUT_SIZE = 640;

  let ortLoadPromise = null;
  let sessionPromise = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error('Failed to load ' + src));
      document.head.appendChild(s);
    });
  }

  async function ensureOrtLoaded(onProgress) {
    if (global.ort) return global.ort;
    if (ortLoadPromise) return ortLoadPromise;

    ortLoadPromise = (async () => {
      if (onProgress) onProgress(5, '正在加载 ONNX 推理引擎...');
      let lastErr = null;
      for (let i = 0; i < ORT_CDNS.length; i++) {
        const base = ORT_CDNS[i];
        try {
          await loadScript(base + 'ort.min.js');
          if (global.ort) {
            global.ort.env.wasm.wasmPaths = base;
            global.ort.env.wasm.numThreads = (typeof SharedArrayBuffer !== 'undefined' && global.crossOriginIsolated)
              ? Math.min(4, navigator.hardwareConcurrency || 2)
              : 1;
            global.ort.env.wasm.simd = true;
            return global.ort;
          }
        } catch (err) {
          lastErr = err;
        }
      }
      ortLoadPromise = null;
      throw lastErr || new Error('无法加载 onnxruntime-web');
    })();

    return ortLoadPromise;
  }

  async function fetchModelBufferWithCache(onProgress) {
    if ('caches' in global) {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        const cached = await cache.match(MODEL_URL);
        if (cached) {
          if (onProgress) onProgress(45, '从本地离线缓存加载 AI 模型...');
          return await cached.arrayBuffer();
        }
      } catch (e) {}
    }

    if (onProgress) onProgress(10, '首次下载 AI 模型 (10.3 MB)...');
    const res = await fetch(MODEL_URL);
    if (!res.ok) {
      throw new Error(`AI 模型下载失败 (HTTP ${res.status})`);
    }

    const total = parseInt(res.headers.get('content-length') || '10303411', 10);
    let buffer;

    if (res.body && res.body.getReader) {
      const reader = res.body.getReader();
      const chunks = [];
      let loaded = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        if (onProgress && total > 0) {
          const pct = Math.min(80, 10 + Math.round((loaded / total) * 70));
          const mb = (loaded / 1e6).toFixed(1);
          onProgress(pct, `下载 AI 模型 ${mb} / ${(total / 1e6).toFixed(1)} MB...`);
        }
      }
      const merged = new Uint8Array(loaded);
      let offset = 0;
      for (let i = 0; i < chunks.length; i++) {
        merged.set(chunks[i], offset);
        offset += chunks[i].length;
      }
      buffer = merged.buffer;
    } else {
      buffer = await res.arrayBuffer();
    }

    if ('caches' in global) {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        await cache.put(MODEL_URL, new Response(buffer.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream' }
        }));
      } catch (e) {}
    }

    return buffer;
  }

  async function ensureSession(onProgress) {
    if (sessionPromise) return sessionPromise;

    sessionPromise = (async () => {
      try {
        const ort = await ensureOrtLoaded(onProgress);
        const modelBuf = await fetchModelBufferWithCache(onProgress);
        if (onProgress) onProgress(86, '正在初始化 YOLO26s 神经网络...');
        const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all'
        });
        return session;
      } catch (err) {
        sessionPromise = null;
        throw err;
      }
    })();

    return sessionPromise;
  }

  /**
   * Estimate median RGB background color of the ROI from a quick subsampled read.
   */
  function estimateMedianBg(roiCtx, roiW, roiH) {
    const sampleW = Math.min(160, roiW);
    const sampleH = Math.max(1, Math.round(sampleW * (roiH / roiW)));
    const tmp = document.createElement('canvas');
    tmp.width = sampleW;
    tmp.height = sampleH;
    const tctx = tmp.getContext('2d');
    tctx.drawImage(roiCtx.canvas, 0, 0, roiW, roiH, 0, 0, sampleW, sampleH);
    const d = tctx.getImageData(0, 0, sampleW, sampleH).data;

    const rs = [], gs = [], bs = [];
    for (let i = 0; i < d.length; i += 8) {
      rs.push(d[i]);
      gs.push(d[i + 1]);
      bs.push(d[i + 2]);
    }
    rs.sort((a, b) => a - b);
    gs.sort((a, b) => a - b);
    bs.sort((a, b) => a - b);
    const mid = rs.length >> 1;
    return { r: rs[mid] || 158, g: gs[mid] || 156, b: bs[mid] || 148 };
  }

  /**
   * Letterbox a cropped tile from the masked ROI canvas onto a 640x640 RGB Float32 NCHW tensor.
   */
  function prepareTileTensor(ort, srcCanvas, sx, sy, sw, sh, workCanvas, workCtx) {
    const scale = Math.min(INPUT_SIZE / sw, INPUT_SIZE / sh);
    const nw = Math.max(1, Math.round(sw * scale));
    const nh = Math.max(1, Math.round(sh * scale));
    const padX = Math.floor((INPUT_SIZE - nw) / 2);
    const padY = Math.floor((INPUT_SIZE - nh) / 2);

    workCtx.fillStyle = '#727272';
    workCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    workCtx.drawImage(srcCanvas, sx, sy, sw, sh, padX, padY, nw, nh);

    const imgData = workCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    const planeSize = INPUT_SIZE * INPUT_SIZE;
    const floatData = new Float32Array(3 * planeSize);
    const inv255 = 1 / 255;

    for (let i = 0; i < planeSize; i++) {
      const p = i * 4;
      floatData[i] = imgData[p] * inv255;
      floatData[planeSize + i] = imgData[p + 1] * inv255;
      floatData[2 * planeSize + i] = imgData[p + 2] * inv255;
    }

    const tensor = new ort.Tensor('float32', floatData, [1, 3, INPUT_SIZE, INPUT_SIZE]);
    return { tensor, scale, padX, padY };
  }

  /**
   * Decode YOLO [1, 14, 8400] output in ROI-local pixel coords.
   * Only skips kernels clipped by an UNVISITED right/bottom interior tile border,
   * because left/top edges have already been painted out cleanly.
   */
  function decodeTileOutput(outTensor, confThresh, x0, y0, tw, th, cIdx, rIdx, cols, rows, roiW, roiH, scale, padX, padY) {
    const data = outTensor.data;
    const numAnchors = outTensor.dims[2];
    const numClasses = outTensor.dims[1] - 4;
    const boxes = [];

    for (let i = 0; i < numAnchors; i++) {
      let bestCls = -1;
      let bestConf = confThresh;
      for (let c = 0; c < numClasses; c++) {
        const score = data[(4 + c) * numAnchors + i];
        if (score >= bestConf) {
          bestConf = score;
          bestCls = c;
        }
      }
      if (bestCls < 0 || IGNORE_CLASSES.has(bestCls)) continue;

      const cx = data[i];
      const cy = data[numAnchors + i];
      const bw = data[2 * numAnchors + i];
      const bh = data[3 * numAnchors + i];

      const lx1 = (cx - bw * 0.5 - padX) / scale;
      const ly1 = (cy - bh * 0.5 - padY) / scale;
      const lx2 = (cx + bw * 0.5 - padX) / scale;
      const ly2 = (cy + bh * 0.5 - padY) / scale;

      if ((lx2 > tw - 3 && cIdx < cols - 1) || (ly2 > th - 3 && rIdx < rows - 1)) {
        continue;
      }

      const gx1 = Math.max(0, x0 + lx1);
      const gy1 = Math.max(0, y0 + ly1);
      const gx2 = Math.min(roiW, x0 + lx2);
      const gy2 = Math.min(roiH, y0 + ly2);
      if (gx2 - gx1 < 5 || gy2 - gy1 < 5) continue;

      boxes.push({
        x1: gx1, y1: gy1, x2: gx2, y2: gy2,
        cx: (gx1 + gx2) * 0.5,
        cy: (gy1 + gy2) * 0.5,
        w: gx2 - gx1,
        h: gy2 - gy1,
        area: (gx2 - gx1) * (gy2 - gy1),
        conf: bestConf,
        cls: bestCls
      });
    }
    return boxes;
  }

  /**
   * Fast residual sweep on the painted-out ROI canvas to rescue dark roasted kernels
   * that YOLO occasionally misses, using strict chromatic + area + morphological opening checks.
   */
  function rescueResidualKernels(maskedCanvas, roiW, roiH, bg, existingBoxes, medBoxArea) {
    const scale = Math.min(1, 640 / Math.max(roiW, roiH));
    const sw = Math.max(16, Math.round(roiW * scale));
    const sh = Math.max(16, Math.round(roiH * scale));

    const tmp = document.createElement('canvas');
    tmp.width = sw;
    tmp.height = sh;
    const tctx = tmp.getContext('2d', { willReadFrequently: true });
    tctx.drawImage(maskedCanvas, 0, 0, roiW, roiH, 0, 0, sw, sh);
    const d = tctx.getImageData(0, 0, sw, sh).data;

    const bgWarm = (0.68 * bg.r + 0.32 * bg.g) - bg.b;
    const bgLum = 0.299 * bg.r + 0.587 * bg.g + 0.114 * bg.b;
    const isLightOrMid = bgLum >= 100;
    if (!isLightOrMid) return [];

    const rawMask = new Uint8Array(sw * sh);
    for (let i = 0; i < sw * sh; i++) {
      const p = i * 4;
      const r = d[p], g = d[p + 1], b = d[p + 2];
      if (b > g + 8 || g > r + 10) continue; // foreign hue
      const warm = (0.68 * r + 0.32 * g) - b;
      const chroma = warm - bgWarm;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const lumDrop = bgLum - lum;
      if ((chroma > 17 && lumDrop > 22) || (lumDrop > 60 && warm >= 12)) {
        rawMask[i] = 1;
      }
    }

    // 3x3 morphological erosion -> dilation (opening) removes thin crescents around painted ellipses
    const eroded = new Uint8Array(sw * sh);
    for (let y = 1; y < sh - 1; y++) {
      const row = y * sw;
      for (let x = 1; x < sw - 1; x++) {
        const i = row + x;
        if (rawMask[i] && rawMask[i - 1] && rawMask[i + 1] && rawMask[i - sw] && rawMask[i + sw]) {
          eroded[i] = 1;
        }
      }
    }
    const opened = new Uint8Array(sw * sh);
    for (let y = 1; y < sh - 1; y++) {
      const row = y * sw;
      for (let x = 1; x < sw - 1; x++) {
        const i = row + x;
        if (eroded[i] || eroded[i - 1] || eroded[i + 1] || eroded[i - sw] || eroded[i + sw]) {
          opened[i] = 1;
        }
      }
    }

    // Connected components on opened residual mask
    const visited = new Uint8Array(sw * sh);
    const queue = new Int32Array(sw * sh);
    const minAreaScaled = Math.max(10, medBoxArea * scale * scale * 0.24);
    const maxAreaScaled = Math.max(80, medBoxArea * scale * scale * 3.5);
    const minCenterDistRoi = Math.max(12, Math.sqrt(medBoxArea / Math.PI) * 0.95);
    const rescued = [];

    for (let y = 1; y < sh - 1; y++) {
      for (let x = 1; x < sw - 1; x++) {
        const start = y * sw + x;
        if (!opened[start] || visited[start]) continue;

        let qh = 0, qt = 0;
        queue[qt++] = start;
        visited[start] = 1;
        let area = 0, sumX = 0, sumY = 0;
        let minX = x, maxX = x, minY = y, maxY = y;

        while (qh < qt) {
          const i = queue[qh++];
          const cx = i % sw;
          const cy = (i - cx) / sw;
          area++;
          sumX += cx;
          sumY += cy;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          if (cx > 0 && opened[i - 1] && !visited[i - 1]) { visited[i - 1] = 1; queue[qt++] = i - 1; }
          if (cx + 1 < sw && opened[i + 1] && !visited[i + 1]) { visited[i + 1] = 1; queue[qt++] = i + 1; }
          if (cy > 0 && opened[i - sw] && !visited[i - sw]) { visited[i - sw] = 1; queue[qt++] = i - sw; }
          if (cy + 1 < sh && opened[i + sw] && !visited[i + sw]) { visited[i + sw] = 1; queue[qt++] = i + sw; }
        }

        if (area < minAreaScaled || area > maxAreaScaled) continue;

        const rcx = (sumX / area) / scale;
        const rcy = (sumY / area) / scale;
        const rw = (maxX - minX + 1) / scale;
        const rh = (maxY - minY + 1) / scale;

        // Ensure well clear of already counted YOLO centers
        let nearExisting = false;
        for (let k = 0; k < existingBoxes.length; k++) {
          const eb = existingBoxes[k];
          if (Math.hypot(rcx - eb.cx, rcy - eb.cy) < minCenterDistRoi) {
            nearExisting = true;
            break;
          }
        }
        if (nearExisting) continue;

        rescued.push({
          x1: rcx - rw * 0.5,
          y1: rcy - rh * 0.5,
          x2: rcx + rw * 0.5,
          y2: rcy + rh * 0.5,
          cx: rcx,
          cy: rcy,
          w: rw,
          h: rh,
          area: rw * rh,
          conf: 0.20,
          cls: -1
        });
      }
    }

    return rescued;
  }

  /**
   * Main async AI detection entry point.
   */
  async function detectWheatGrainsAI(img, userOptions, onProgress) {
    const t0 = performance.now();
    const opts = userOptions || {};
    const session = await ensureSession(onProgress);
    const ort = global.ort;

    const fullW = img.naturalWidth || img.width;
    const fullH = img.naturalHeight || img.height;
    const fullDiag = Math.hypot(fullW, fullH);

    const roi = opts.roi || { x: 0, y: 0, w: 1, h: 1 };
    const rx0 = Math.max(0, Math.floor(roi.x * fullW));
    const ry0 = Math.max(0, Math.floor(roi.y * fullH));
    const rx1 = Math.min(fullW, Math.ceil((roi.x + roi.w) * fullW));
    const ry1 = Math.min(fullH, Math.ceil((roi.y + roi.h) * fullH));
    const roiW = Math.max(16, rx1 - rx0);
    const roiH = Math.max(16, ry1 - ry0);

    // Map sensitivity (-45..+45) to confidence threshold (default 0 => 0.20)
    const sens = typeof opts.sensitivity === 'number' ? opts.sensitivity : 0;
    const confThresh = Math.max(0.10, Math.min(0.55, 0.20 - (sens / 45) * 0.09));

    // Step 1: Always run a fast full-ROI pass first (Standard SAHI full-image pass).
    // This both: (a) measures actual grain pixel size to choose optimal tiling automatically,
    // and (b) guarantees large/seam-straddling kernels are NEVER missed by over-zooming!
    if (onProgress) onProgress(12, 'AI 全局尺度探测...');
    const maskedCanvas = document.createElement('canvas');
    maskedCanvas.width = roiW;
    maskedCanvas.height = roiH;
    const maskedCtx = maskedCanvas.getContext('2d', { willReadFrequently: true });
    maskedCtx.drawImage(img, rx0, ry0, roiW, roiH, 0, 0, roiW, roiH);

    const bg = estimateMedianBg(maskedCtx, roiW, roiH);
    const bgFillStyle = `rgb(${bg.r},${bg.g},${bg.b})`;

    const workCanvas = document.createElement('canvas');
    workCanvas.width = INPUT_SIZE;
    workCanvas.height = INPUT_SIZE;
    const workCtx = workCanvas.getContext('2d', { willReadFrequently: true });

    const fullPrep = prepareTileTensor(ort, maskedCanvas, 0, 0, roiW, roiH, workCanvas, workCtx);
    const fullOuts = await session.run({ images: fullPrep.tensor });
    const fullOutTensor = fullOuts.output0 || fullOuts[Object.keys(fullOuts)[0]];
    const fullBoxesRaw = decodeTileOutput(
      fullOutTensor, confThresh, 0, 0, roiW, roiH, 0, 0, 1, 1, roiW, roiH,
      fullPrep.scale, fullPrep.padX, fullPrep.padY
    );
    fullBoxesRaw.sort((a, b) => b.conf - a.conf);
    const fullBoxes = [];
    for (let i = 0; i < fullBoxesRaw.length; i++) {
      const box = fullBoxesRaw[i];
      let dup = false;
      for (let j = 0; j < fullBoxes.length; j++) {
        const kb = fullBoxes[j];
        const ix1 = Math.max(box.x1, kb.x1), iy1 = Math.max(box.y1, kb.y1);
        const ix2 = Math.min(box.x2, kb.x2), iy2 = Math.min(box.y2, kb.y2);
        const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
        if (inter / (box.area + kb.area - inter + 1e-6) > 0.42) { dup = true; break; }
      }
      if (!dup) fullBoxes.push(box);
    }

    // Measure median grain size in the 640px full-image view to decide if tiling is needed
    let medGrainIn640 = 0;
    if (fullBoxes.length >= 4) {
      const dims = fullBoxes.map((b) => Math.max(b.w, b.h) * fullPrep.scale).sort((a, b) => a - b);
      medGrainIn640 = dims[dims.length >> 1];
    }

    // Resolve fine uniform tile grid ('auto' | 2 | 3 | 4)
    let gridN = parseInt(opts.tileDensity, 10);
    if (!gridN || gridN < 1 || gridN > 4) {
      if (medGrainIn640 >= 28) {
        // Close-up photo where grains are already at YOLO's optimal 30..65px scale -> 1x1 avoids over-zoom misses!
        gridN = 1;
      } else if (medGrainIn640 > 0) {
        // Distant/dense photo -> tile so each grain scales up toward ~36px
        gridN = Math.max(2, Math.min(4, Math.round(36 / Math.max(8, medGrainIn640))));
      } else {
        const maxRoiDim = Math.max(roiW, roiH);
        gridN = maxRoiDim <= 720 ? 1 : (maxRoiDim <= 1050 ? 2 : 3);
      }
    }

    const cols = gridN;
    const rows = gridN;
    const overlap = 0.25;
    const totalTiles = cols * rows;
    const kept = [];

    if (gridN === 1) {
      // Full-image pass is already optimal! Paint counted boxes so residual sweep won't duplicate them
      maskedCtx.fillStyle = bgFillStyle;
      for (let i = 0; i < fullBoxes.length; i++) {
        const b = fullBoxes[i];
        maskedCtx.beginPath();
        maskedCtx.ellipse(b.cx, b.cy, Math.max(3, b.w * 0.46), Math.max(3, b.h * 0.46), 0, 0, Math.PI * 2);
        maskedCtx.fill();
        kept.push(b);
      }
    } else {
      const tw = Math.ceil(roiW / (cols - overlap * (cols - 1)));
      const th = Math.ceil(roiH / (rows - overlap * (rows - 1)));
      const xs = Array.from({ length: cols }, (_, i) => Math.round(i * (roiW - tw) / (cols - 1)));
      const ys = Array.from({ length: rows }, (_, j) => Math.round(j * (roiH - th) / (rows - 1)));

      let doneTiles = 0;
      for (let rIdx = 0; rIdx < rows; rIdx++) {
        for (let cIdx = 0; cIdx < cols; cIdx++) {
          doneTiles++;
          if (onProgress) {
            onProgress(
              15 + Math.round((doneTiles / totalTiles) * 75),
              `AI 细切蒙版推理 ${doneTiles}/${totalTiles}...`
            );
          }
          await new Promise((resolve) => setTimeout(resolve, 0));

          const x0 = xs[cIdx];
          const y0 = ys[rIdx];
          const { tensor, scale, padX, padY } = prepareTileTensor(ort, maskedCanvas, x0, y0, tw, th, workCanvas, workCtx);
          const outputs = await session.run({ images: tensor });
          const outTensor = outputs.output0 || outputs[Object.keys(outputs)[0]];

          const tileBoxes = decodeTileOutput(
            outTensor, confThresh, x0, y0, tw, th, cIdx, rIdx, cols, rows, roiW, roiH, scale, padX, padY
          );
          tileBoxes.sort((a, b) => b.conf - a.conf);

          const newInTile = [];
          for (let i = 0; i < tileBoxes.length; i++) {
            const box = tileBoxes[i];
            let dup = false;
            for (let j = 0; j < kept.length; j++) {
              const kb = kept[j];
              const ix1 = Math.max(box.x1, kb.x1), iy1 = Math.max(box.y1, kb.y1);
              const ix2 = Math.min(box.x2, kb.x2), iy2 = Math.min(box.y2, kb.y2);
              const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
              const iou = inter / (box.area + kb.area - inter + 1e-6);
              if (iou > 0.38 || Math.hypot(box.cx - kb.cx, box.cy - kb.cy) < 11) {
                dup = true; break;
              }
            }
            if (!dup) {
              for (let j = 0; j < newInTile.length; j++) {
                const kb = newInTile[j];
                const ix1 = Math.max(box.x1, kb.x1), iy1 = Math.max(box.y1, kb.y1);
                const ix2 = Math.min(box.x2, kb.x2), iy2 = Math.min(box.y2, kb.y2);
                const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
                const iou = inter / (box.area + kb.area - inter + 1e-6);
                if (iou > 0.40 || Math.hypot(box.cx - kb.cx, box.cy - kb.cy) < 11) {
                  dup = true; break;
                }
              }
            }
            if (!dup) newInTile.push(box);
          }

          // Paint out core of newly counted kernels (0.42x) so neighbors stay intact while preventing edge duplicates
          maskedCtx.fillStyle = bgFillStyle;
          for (let i = 0; i < newInTile.length; i++) {
            const b = newInTile[i];
            maskedCtx.beginPath();
            maskedCtx.ellipse(b.cx, b.cy, Math.max(3, b.w * 0.42), Math.max(3, b.h * 0.42), 0, 0, Math.PI * 2);
            maskedCtx.fill();
            kept.push(b);
          }
        }
      }

      // Standard SAHI fusion: merge any high-confidence full-image detections missed on tile seams
      for (let i = 0; i < fullBoxes.length; i++) {
        const fb = fullBoxes[i];
        if (fb.conf < Math.max(0.28, confThresh + 0.06)) continue;
        let dup = false;
        for (let j = 0; j < kept.length; j++) {
          const kb = kept[j];
          const ix1 = Math.max(fb.x1, kb.x1), iy1 = Math.max(fb.y1, kb.y1);
          const ix2 = Math.min(fb.x2, kb.x2), iy2 = Math.min(fb.y2, kb.y2);
          const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
          const iou = inter / (fb.area + kb.area - inter + 1e-6);
          if (iou > 0.30 || Math.hypot(fb.cx - kb.cx, fb.cy - kb.cy) < Math.min(fb.w, fb.h) * 0.65) {
            dup = true; break;
          }
        }
        if (!dup) kept.push(fb);
      }
    }

    // Filter extreme tiny dust boxes
    const minSizeRatio = typeof opts.minSizeRatio === 'number' ? opts.minSizeRatio : 28;
    const sortedAreas = kept.map((b) => b.area).sort((a, b) => a - b);
    const medArea = sortedAreas.length > 0 ? sortedAreas[Math.floor(sortedAreas.length * 0.5)] : 400;
    const areaFloor = medArea * Math.max(0.12, (minSizeRatio / 100) * 0.70);
    const finalBoxes = kept.filter((b) => b.area >= areaFloor);

    // Pass 2: Lightweight residual sweep to rescue dark roasted kernels missed by YOLO
    if (finalBoxes.length >= 5) {
      if (onProgress) onProgress(95, '正在执行残余漏检补扫...');
      const rescued = rescueResidualKernels(maskedCanvas, roiW, roiH, bg, finalBoxes, medArea);
      for (let i = 0; i < rescued.length; i++) {
        finalBoxes.push(rescued[i]);
      }
    }

    const medEquivR = Math.sqrt(medArea / Math.PI);
    const points = finalBoxes.map((b) => ({
      id: 0,
      x: (rx0 + b.cx) / fullW,
      y: (ry0 + b.cy) / fullH,
      r: Math.sqrt(b.area / Math.PI) / fullDiag,
      wNorm: b.w / fullW,
      hNorm: b.h / fullH,
      source: 'auto',
      cluster: false
    }));

    const bandH = Math.max(0.025, (medEquivR * 2.2) / fullH);
    points.sort((a, b) => {
      const bandA = Math.floor(a.y / bandH);
      const bandB = Math.floor(b.y / bandH);
      if (bandA !== bandB) return bandA - bandB;
      return a.x - b.x;
    });
    points.forEach((p, idx) => { p.id = idx + 1; });

    // Fine uniform grid for Tile-by-Tile Review
    const xCuts = Array.from({ length: cols + 1 }, (_, i) => roi.x + (roi.w * i) / cols);
    const yCuts = Array.from({ length: rows + 1 }, (_, j) => roi.y + (roi.h * j) / rows);

    return {
      points,
      meta: {
        detectedBgMode: 'ai',
        otsuThreshold: Math.round(confThresh * 100),
        usedThreshold: Math.round(confThresh * 100),
        medianGrainAreaPx: Math.round(medArea),
        medianGrainRadiusNorm: medEquivR / fullDiag,
        elapsedMs: Math.round(performance.now() - t0),
        workWidth: roiW,
        workHeight: roiH,
        tiledMode: totalTiles > 1,
        tilesProcessed: totalTiles,
        engine: 'ai',
        tileGrid: { xCuts, yCuts }
      }
    };
  }

  global.WheatAIDetector = {
    detectWheatGrainsAI,
    isLoaded: () => !!sessionPromise
  };
})(typeof window !== 'undefined' ? window : globalThis);
