/**
 * Offline Browser AI Wheat Grain Detector (YOLO26s ONNX + SAHI Tiled Inference)
 *
 * Uses onnxruntime-web (WASM) to run a quantized 10.3MB YOLO26s wheat kernel model
 * directly inside the browser with zero server calls. The ONNX model is cached in
 * Cache Storage on first load for permanent offline PWA usage.
 *
 * Model classes (HRW Wheat Grading):
 *   0: Stones (filtered out)
 *   1: Shrunken
 *   2: HRW_wheat
 *   3: Sorghum
 *   4: Damaged_kernels
 *   5: HRS_wheat
 *   6: HW_wheat
 *   7: SRW_wheat
 *   8: Durum_wheat
 *   9: Dockage (filtered out)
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
  let activeOrtBase = ORT_CDNS[0];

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
            activeOrtBase = base;
            // Configure WASM paths and single-thread fallback for broad iOS/Android compatibility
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
    // 1. Try persistent Cache Storage first for instant offline load
    if ('caches' in global) {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        const cached = await cache.match(MODEL_URL);
        if (cached) {
          if (onProgress) onProgress(45, '从本地离线缓存加载 AI 模型...');
          return await cached.arrayBuffer();
        }
      } catch (e) {
        // Ignore cache read error and fall back to network
      }
    }

    // 2. Fetch from same-origin GitHub Pages with streaming progress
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

    // 3. Persist into Cache Storage so future runs work 100% offline
    if ('caches' in global) {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        await cache.put(MODEL_URL, new Response(buffer.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream' }
        }));
      } catch (e) {
        // Non-fatal if storage quota is full
      }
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
   * Letterbox a cropped tile from source HTMLImageElement onto a 640x640 RGB Float32 NCHW tensor.
   */
  function prepareTileTensor(ort, img, sx, sy, sw, sh, workCanvas, workCtx) {
    const scale = Math.min(INPUT_SIZE / sw, INPUT_SIZE / sh);
    const nw = Math.max(1, Math.round(sw * scale));
    const nh = Math.max(1, Math.round(sh * scale));
    const padX = Math.floor((INPUT_SIZE - nw) / 2);
    const padY = Math.floor((INPUT_SIZE - nh) / 2);

    workCtx.fillStyle = '#727272'; // YOLO letterbox gray (114, 114, 114)
    workCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    workCtx.drawImage(img, sx, sy, sw, sh, padX, padY, nw, nh);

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
   * Decode YOLO [1, 14, 8400] detection output into full-image boxes.
   */
  function decodeTileOutput(outTensor, confThresh, x0, y0, tw, th, rx0, ry0, rx1, ry1, scale, padX, padY) {
    const data = outTensor.data;
    const numAnchors = outTensor.dims[2]; // 8400
    const numClasses = outTensor.dims[1] - 4; // 10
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

      // Skip grains clipped on an interior tile edge (they are seen intact by the overlapping neighbor)
      if ((lx1 < 2 && x0 > rx0) || (ly1 < 2 && y0 > ry0) ||
          (lx2 > tw - 2 && x0 + tw < rx1) || (ly2 > th - 2 && y0 + th < ry1)) {
        continue;
      }

      const gx1 = Math.max(rx0, x0 + lx1);
      const gy1 = Math.max(ry0, y0 + ly1);
      const gx2 = Math.min(rx1, x0 + lx2);
      const gy2 = Math.min(ry1, y0 + ly2);
      if (gx2 <= gx1 + 2 || gy2 <= gy1 + 2) continue;

      boxes.push({
        x1: gx1, y1: gy1, x2: gx2, y2: gy2,
        cx: (gx1 + gx2) * 0.5,
        cy: (gy1 + gy2) * 0.5,
        area: (gx2 - gx1) * (gy2 - gy1),
        conf: bestConf,
        cls: bestCls
      });
    }
    return boxes;
  }

  /**
   * Main async AI detection entry point (SAHI tiled inference).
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

    // Map sensitivity slider (-45..+45) to confidence threshold (default 0 => 0.22)
    const sens = typeof opts.sensitivity === 'number' ? opts.sensitivity : 0;
    const confThresh = Math.max(0.10, Math.min(0.55, 0.22 - (sens / 45) * 0.10));

    // Choose 1x1, 2x2, or 3x3 SAHI grid based on ROI resolution
    const maxRoiDim = Math.max(roiW, roiH);
    const cols = maxRoiDim <= 760 ? 1 : (maxRoiDim <= 1700 ? 2 : 3);
    const rows = maxRoiDim <= 760 ? 1 : (maxRoiDim <= 1700 ? 2 : 3);
    const overlap = 0.22;

    const tw = cols === 1 ? roiW : Math.ceil(roiW / (cols - overlap * (cols - 1)));
    const th = rows === 1 ? roiH : Math.ceil(roiH / (rows - overlap * (rows - 1)));

    const xs = cols === 1 ? [rx0] : Array.from({ length: cols }, (_, i) =>
      Math.round(rx0 + i * (roiW - tw) / (cols - 1))
    );
    const ys = rows === 1 ? [ry0] : Array.from({ length: rows }, (_, j) =>
      Math.round(ry0 + j * (roiH - th) / (rows - 1))
    );

    const workCanvas = document.createElement('canvas');
    workCanvas.width = INPUT_SIZE;
    workCanvas.height = INPUT_SIZE;
    const workCtx = workCanvas.getContext('2d', { willReadFrequently: true });

    const allBoxes = [];
    const totalTiles = xs.length * ys.length;
    let doneTiles = 0;

    for (let r = 0; r < ys.length; r++) {
      for (let c = 0; c < xs.length; c++) {
        doneTiles++;
        if (onProgress) {
          onProgress(
            Math.round((doneTiles / totalTiles) * 95),
            `AI 切块推理 ${doneTiles}/${totalTiles}...`
          );
        }
        // Yield briefly to keep mobile UI spinner smooth
        await new Promise((resolve) => setTimeout(resolve, 0));

        const x0 = xs[c];
        const y0 = ys[r];
        const { tensor, scale, padX, padY } = prepareTileTensor(ort, img, x0, y0, tw, th, workCanvas, workCtx);
        const outputs = await session.run({ images: tensor });
        const outTensor = outputs.output0 || outputs[Object.keys(outputs)[0]];

        const tileBoxes = decodeTileOutput(
          outTensor, confThresh, x0, y0, tw, th, rx0, ry0, rx1, ry1, scale, padX, padY
        );
        for (let k = 0; k < tileBoxes.length; k++) {
          allBoxes.push(tileBoxes[k]);
        }
      }
    }

    // Filter extreme tiny dust boxes relative to median box area
    const minSizeRatio = typeof opts.minSizeRatio === 'number' ? opts.minSizeRatio : 28;
    const sortedAreas = allBoxes.map((b) => b.area).sort((a, b) => a - b);
    const medArea = sortedAreas.length > 0 ? sortedAreas[Math.floor(sortedAreas.length * 0.5)] : 400;
    const areaFloor = medArea * Math.max(0.12, (minSizeRatio / 100) * 0.72);
    const filtered = allBoxes.filter((b) => b.area >= areaFloor);

    // Global cross-tile NMS
    filtered.sort((a, b) => b.conf - a.conf);
    const medEquivR = Math.sqrt(medArea / Math.PI);
    const minCenterDist = Math.max(8, medEquivR * 0.72);
    const kept = [];

    for (let i = 0; i < filtered.length; i++) {
      const box = filtered[i];
      let dup = false;
      for (let j = 0; j < kept.length; j++) {
        const kb = kept[j];
        const ix1 = Math.max(box.x1, kb.x1);
        const iy1 = Math.max(box.y1, kb.y1);
        const ix2 = Math.min(box.x2, kb.x2);
        const iy2 = Math.min(box.y2, kb.y2);
        const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
        const iou = inter / (box.area + kb.area - inter + 1e-6);
        const dist = Math.hypot(box.cx - kb.cx, box.cy - kb.cy);
        if (iou > 0.42 || dist < minCenterDist) {
          dup = true;
          break;
        }
      }
      if (!dup) kept.push(box);
    }

    const points = kept.map((b) => ({
      id: 0,
      x: b.cx / fullW,
      y: b.cy / fullH,
      r: Math.sqrt(b.area / Math.PI) / fullDiag,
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

    // Uniform tile grid for Tile-by-Tile Review compatibility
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
