/**
 * Main Application Controller for 麦粒点数 (Wheat Counter PWA)
 */
(function () {
  'use strict';

  const TOOL_HINTS = {
    smart: '智能修正：点空白麦粒 +1 · 点已有标记 -1 · 双指/滚轮缩放',
    add:   '仅添加模式：点击漏检麦粒位置 +1（防误删邻近标记）',
    erase: '滑动橡皮擦：点按或手指涂抹，快速批量清除误检标记',
    pan:   '平移浏览模式：单指自由拖拽查看细节，不修改任何标记',
    roi:   '框选计数区域：拖动金色四角调整范围，松手自动重新识别'
  };

  const BG_LABELS = {
    light: '已识别为浅色背景',
    dark:  '已识别为深色背景',
    color: '已识别为彩色衬底'
  };

  const MAX_HISTORY = 80;

  const state = {
    currentRecordId: null,
    image: null,
    imageDataCache: null,
    points: [],
    autoInitialCount: 0,
    manualAddedCount: 0,
    manualRemovedCount: 0,
    medianRadiusNorm: 0.016,
    undoStack: [],
    redoStack: [],
    params: {
      engine: (function () { try { return localStorage.getItem('wheat_engine') || 'cv'; } catch (e) { return 'cv'; } })(),
      tileDensity: 'auto',
      bgMode: 'auto',
      sensitivity: 0,
      splitStrength: 55,
      minSizeRatio: 28,
      roi: null
    },
    visual: {
      showNumbers: true,
      maskCounted: false,
      markerScale: 1.0,
      themeKey: 'emerald'
    },
    batchNote: '',
    weightGrams: '',
    tileGrid: null,
    tileReview: {
      active: false,
      tiles: [],
      index: 0
    },
    detectTimer: null,
    deferredInstallPrompt: null
  };

  // DOM References
  const $ = (id) => document.getElementById(id);
  const elApp = $('app');
  const elHudTotal = $('hud-total-count');
  const elHudAuto = $('hud-auto-count');
  const elHudAdd = $('hud-manual-add');
  const elHudDel = $('hud-manual-del');
  const elStageHint = $('stage-hint');
  const elZoomReadout = $('zoom-readout');
  const elDetectingPill = $('detecting-pill');
  const elDetectingPillText = $('detecting-pill-text');
  const btnEngineToggle = $('btn-engine-toggle');
  const btnMaskToggle = $('btn-mask-toggle');
  const toggleMaskCounted = $('toggle-mask-counted');
  const lblEnginePill = $('lbl-engine-pill');
  const lblEngineDesc = $('lbl-engine-desc');
  const lblTileDensity = $('lbl-tile-density');
  const elTuningSheet = $('tuning-sheet');
  const elDetectMeta = $('detect-meta-text');
  const elToast = $('toast');

  const btnUndo = $('btn-undo');
  const btnRedo = $('btn-redo');
  const btnCompare = $('btn-compare');
  const btnTileReview = $('btn-tile-review');
  const elTileReviewBar = $('tile-review-bar');
  const elTileReviewIdx = $('tile-review-index');
  const elTileReviewCnt = $('tile-review-count');
  const btnTilePrev = $('btn-tile-prev');
  const btnTileNext = $('btn-tile-next');
  const btnTileExit = $('btn-tile-exit');
  const btnToggleSheet = $('btn-toggle-sheet');
  const btnClearRoi = $('btn-clear-roi');

  const inputCameraFallback = $('input-camera-fallback');
  const inputAlbumFile = $('input-album-file');
  const inputBatchNote = $('input-batch-note');
  const inputWeightGrams = $('input-weight-grams');

  // Toast helper
  let toastTimer = null;
  function showToast(msg, duration) {
    elToast.textContent = msg;
    elToast.classList.add('visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      elToast.classList.remove('visible');
    }, duration || 2200);
  }

  // Deep clone points for undo/redo snapshots
  function clonePoints(pts) {
    return pts.map((p) => Object.assign({}, p));
  }

  function snapshotState() {
    return {
      points: clonePoints(state.points),
      autoInitialCount: state.autoInitialCount,
      manualAddedCount: state.manualAddedCount,
      manualRemovedCount: state.manualRemovedCount
    };
  }

  function pushUndoSnapshot() {
    state.undoStack.push(snapshotState());
    if (state.undoStack.length > MAX_HISTORY) state.undoStack.shift();
    state.redoStack.length = 0;
    updateUndoRedoButtons();
  }

  function applySnapshot(snap) {
    state.points = clonePoints(snap.points);
    state.autoInitialCount = snap.autoInitialCount;
    state.manualAddedCount = snap.manualAddedCount;
    state.manualRemovedCount = snap.manualRemovedCount;
    stage.setPoints(state.points, state.medianRadiusNorm);
    updateCountHud(true);
    updateUndoRedoButtons();
  }

  function undo() {
    if (state.undoStack.length === 0) return;
    state.redoStack.push(snapshotState());
    applySnapshot(state.undoStack.pop());
    showToast('已撤销一步', 1100);
  }

  function redo() {
    if (state.redoStack.length === 0) return;
    state.undoStack.push(snapshotState());
    applySnapshot(state.redoStack.pop());
    showToast('已重做一步', 1100);
  }

  function updateUndoRedoButtons() {
    btnUndo.disabled = state.undoStack.length === 0;
    btnRedo.disabled = state.redoStack.length === 0;
  }

  function updateCountHud(animate) {
    const total = state.points.length;
    elHudTotal.textContent = String(total);
    if (animate) {
      elHudTotal.classList.remove('bump');
      void elHudTotal.offsetWidth;
      elHudTotal.classList.add('bump');
      setTimeout(() => elHudTotal.classList.remove('bump'), 140);
    }

    elHudAuto.textContent = String(state.autoInitialCount);
    if (state.manualAddedCount > 0) {
      elHudAdd.hidden = false;
      elHudAdd.textContent = '+' + state.manualAddedCount;
    } else {
      elHudAdd.hidden = true;
    }

    if (state.manualRemovedCount > 0) {
      elHudDel.hidden = false;
      elHudDel.textContent = '-' + state.manualRemovedCount;
    } else {
      elHudDel.hidden = true;
    }

    updateTGWDisplay();
    updateTileReviewBar();
  }

  /* ==================== Tile-by-Tile Review Mode ==================== */

  function buildReviewTiles() {
    const grid = state.tileGrid;
    let xCuts, yCuts;
    if (grid && grid.xCuts && grid.xCuts.length >= 3 && grid.yCuts && grid.yCuts.length >= 3) {
      xCuts = grid.xCuts;
      yCuts = grid.yCuts;
    } else {
      const r = state.params.roi || { x: 0, y: 0, w: 1, h: 1 };
      xCuts = [r.x, r.x + r.w / 2, r.x + r.w];
      yCuts = [r.y, r.y + r.h / 2, r.y + r.h];
    }
    const tiles = [];
    for (let row = 0; row < yCuts.length - 1; row++) {
      for (let col = 0; col < xCuts.length - 1; col++) {
        tiles.push({
          x: xCuts[col],
          y: yCuts[row],
          w: xCuts[col + 1] - xCuts[col],
          h: yCuts[row + 1] - yCuts[row],
          isLastCol: col === xCuts.length - 2,
          isLastRow: row === yCuts.length - 2
        });
      }
    }
    return { tiles, grid: { xCuts, yCuts } };
  }

  function countPointsInTile(tile) {
    let cnt = 0;
    for (let i = 0; i < state.points.length; i++) {
      const p = state.points[i];
      const inX = p.x >= tile.x && (tile.isLastCol ? p.x <= tile.x + tile.w : p.x < tile.x + tile.w);
      const inY = p.y >= tile.y && (tile.isLastRow ? p.y <= tile.y + tile.h : p.y < tile.y + tile.h);
      if (inX && inY) cnt++;
    }
    return cnt;
  }

  function updateTileReviewBar() {
    if (!state.tileReview.active || state.tileReview.tiles.length === 0) return;
    const idx = state.tileReview.index;
    const total = state.tileReview.tiles.length;
    const tile = state.tileReview.tiles[idx];
    elTileReviewIdx.textContent = `第 ${idx + 1}/${total} 块`;
    elTileReviewCnt.textContent = `本块 ${countPointsInTile(tile)} 粒`;
    btnTilePrev.disabled = idx <= 0;
    btnTileNext.disabled = idx >= total - 1;
  }

  function focusCurrentReviewTile() {
    const tile = state.tileReview.tiles[state.tileReview.index];
    if (!tile) return;
    stage.setTileFocus(tile, state.tileReview.grid);
    updateTileReviewBar();
  }

  function startTileReview() {
    if (!state.image) return;
    const built = buildReviewTiles();
    state.tileReview.active = true;
    state.tileReview.tiles = built.tiles;
    state.tileReview.grid = built.grid;
    state.tileReview.index = 0;
    elTileReviewBar.hidden = false;
    elStageHint.style.opacity = '0';
    btnTileReview.classList.add('active');
    focusCurrentReviewTile();
    showToast(`已进入逐块复核（共 ${built.tiles.length} 块），边缘麦粒严格只归属一块`);
  }

  function stopTileReview(resetView) {
    if (!state.tileReview.active) return;
    state.tileReview.active = false;
    elTileReviewBar.hidden = true;
    elStageHint.style.opacity = '';
    btnTileReview.classList.remove('active');
    if (resetView !== false) {
      stage.setTileFocus(null, null);
    } else {
      stage.tileFocus = null;
      stage.requestRender();
    }
  }

  function updateTGWDisplay() {
    const w = parseFloat(state.weightGrams);
    const n = state.points.length;
    const elVal = $('tgw-value');
    const elSub = $('tgw-sub-note');
    if (w > 0 && n > 0) {
      const tgw = ((w / n) * 1000).toFixed(2);
      elVal.textContent = tgw + ' g';
      elSub.textContent = `${w}g ÷ ${n} 粒 × 1000`;
    } else {
      elVal.textContent = '-- g';
      elSub.textContent = n > 0 ? '输入称重质量后自动换算千粒重' : '需先识别麦粒并输入称重质量';
    }
  }

  /* ==================== Initialize Stage & Camera ==================== */

  const stage = new window.CountingStage($('main-canvas'), $('stage-container'), {
    onAddPoint(nx, ny) {
      pushUndoSnapshot();
      state.points.push({
        id: Date.now() + Math.random(),
        x: nx,
        y: ny,
        r: state.medianRadiusNorm,
        source: 'manual'
      });
      state.manualAddedCount++;
      stage.setPoints(state.points);
      updateCountHud(true);
    },
    onRemovePoint(index) {
      if (index < 0 || index >= state.points.length) return;
      pushUndoSnapshot();
      const removed = state.points.splice(index, 1)[0];
      if (removed.source === 'manual') {
        state.manualAddedCount = Math.max(0, state.manualAddedCount - 1);
      } else {
        state.manualRemovedCount++;
      }
      stage.setPoints(state.points);
      updateCountHud(true);
    },
    onEraseBatchStart() {
      pushUndoSnapshot();
    },
    onRemoveIndices(indices) {
      // indices sorted ascending; remove from back
      for (let i = indices.length - 1; i >= 0; i--) {
        const removed = state.points.splice(indices[i], 1)[0];
        if (!removed) continue;
        if (removed.source === 'manual') {
          state.manualAddedCount = Math.max(0, state.manualAddedCount - 1);
        } else {
          state.manualRemovedCount++;
        }
      }
      stage.setPoints(state.points);
      updateCountHud(true);
    },
    onEraseBatchEnd() {
      updateUndoRedoButtons();
    },
    onRoiChange(roi, commit) {
      state.params.roi = roi ? Object.assign({}, roi) : null;
      btnClearRoi.disabled = !state.params.roi;
      if (commit && state.image) {
        runDetection(true);
      }
    },
    onZoomChange(ratio) {
      elZoomReadout.textContent = ratio.toFixed(1) + 'x';
    }
  });

  const camera = new window.WheatCamera(
    {
      modal: $('camera-modal'),
      video: $('camera-video'),
      grid: $('camera-grid'),
      btnTorch: $('btn-cam-torch'),
      btnGrid: $('btn-cam-grid'),
      btnShutter: $('btn-cam-shutter'),
      btnClose: $('btn-cam-close'),
      btnFallback: $('btn-cam-fallback')
    },
    (dataUrl) => loadImageFromSrc(dataUrl, { autoDetect: true }),
    () => inputCameraFallback.click()
  );

  /* ==================== Image Loading & Detection ==================== */

  function extractWorkingImageData(img) {
    const sw = img.naturalWidth || img.width;
    const sh = img.naturalHeight || img.height;
    const maxEdge = 1280;
    const scale = Math.min(1, maxEdge / Math.max(sw, sh));
    const w = Math.max(1, Math.round(sw * scale));
    const h = Math.max(1, Math.round(sh * scale));
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h);
  }

  function loadImageFromSrc(src, options) {
    const opts = options || {};
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      state.image = img;
      state.imageDataCache = extractWorkingImageData(img);
      state.currentRecordId = opts.recordId || null;
      state.undoStack.length = 0;
      state.redoStack.length = 0;
      updateUndoRedoButtons();

      elApp.classList.add('mode-workspace');
      stage.setImage(img);

      if (opts.restoreRecord) {
        const rec = opts.restoreRecord;
        state.points = clonePoints(rec.points || []);
        state.autoInitialCount = rec.autoInitialCount ?? state.points.length;
        state.manualAddedCount = rec.manualAddedCount ?? rec.manualAdded ?? 0;
        state.manualRemovedCount = rec.manualRemovedCount ?? rec.manualRemoved ?? 0;
        state.medianRadiusNorm = rec.medianRadiusNorm || 0.016;
        state.params = Object.assign(
          { bgMode: 'auto', sensitivity: 0, splitStrength: 55, minSizeRatio: 28, roi: null },
          rec.params || {}
        );
        state.batchNote = rec.note || '';
        state.weightGrams = rec.weightGrams > 0 ? String(rec.weightGrams) : '';
        syncParamsToUI();
        stage.roi = state.params.roi ? Object.assign({}, state.params.roi) : null;
        btnClearRoi.disabled = !stage.roi;
        stage.setPoints(state.points, state.medianRadiusNorm);
        updateCountHud(false);
        showToast(`已载入记录：${state.points.length} 粒，可继续修正`);
      } else {
        state.params.roi = null;
        state.batchNote = opts.defaultNote || '';
        state.weightGrams = '';
        syncParamsToUI();
        btnClearRoi.disabled = true;
        if (opts.autoDetect !== false) {
          runDetection(false);
        }
      }
    };
    img.onerror = () => {
      showToast('图片加载失败，请重试');
    };
    img.src = src;
  }

  function loadImageFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      showToast('请选择有效的图片文件');
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      loadImageFromSrc(e.target.result, { autoDetect: true });
    };
    reader.readAsDataURL(file);
  }

  function runDetection(recordUndo) {
    if (!state.imageDataCache) return;
    const isAI = state.params.engine === 'ai' && !!window.WheatAIDetector;
    elDetectingPillText.textContent = isAI ? '正在启动 AI 深度模型...' : '正在识别烘干麦粒...';
    elDetectingPill.classList.add('visible');

    // Yield one frame so spinner paints cleanly before inference
    requestAnimationFrame(() => {
      setTimeout(async () => {
        try {
          if (recordUndo && state.points.length > 0) {
            pushUndoSnapshot();
          }
          let result;
          if (isAI) {
            result = await window.WheatAIDetector.detectWheatGrainsAI(
              state.image,
              state.params,
              (pct, msg) => {
                if (msg) elDetectingPillText.textContent = msg;
              }
            );
          } else {
            result = window.WheatDetector.detectWheatGrains(state.imageDataCache, state.params);
          }
          state.points = result.points;
          state.autoInitialCount = result.points.length;
          state.manualAddedCount = 0;
          state.manualRemovedCount = 0;
          state.medianRadiusNorm = result.meta.medianGrainRadiusNorm || 0.016;
          state.tileGrid = result.meta.tileGrid || null;
          if (state.tileReview.active) stopTileReview(false);

          stage.setPoints(state.points, state.medianRadiusNorm);
          updateCountHud(true);

          if (isAI) {
            elDetectMeta.textContent = `YOLO26s(${result.meta.tilesProcessed}块) · ${(result.meta.elapsedMs / 1000).toFixed(1)}s · 置信度 ${result.meta.usedThreshold}%`;
            $('lbl-bg-detected').textContent = 'AI 模型自动抗反光/过滤杂质';
            showToast(`AI 深度识别完成：共 ${state.points.length} 粒，可直接点按修正`);
          } else {
            const tileTag = result.meta.tiledMode ? `分块精算(${result.meta.tilesProcessed}块) · ` : '';
            elDetectMeta.textContent = `${tileTag}${result.meta.elapsedMs}ms · 阈值 ${result.meta.usedThreshold}`;
            $('lbl-bg-detected').textContent = state.params.bgMode === 'auto'
              ? (BG_LABELS[result.meta.detectedBgMode] || '自动判断')
              : (state.params.bgMode === 'light' ? '手动：白纸浅底' : '手动：深色背景');
            showToast(`自动识别完成：共 ${state.points.length} 粒，可直接点按修正`);
          }
        } catch (err) {
          console.error('Detection error:', err);
          if (isAI) {
            showToast('AI 模型加载失败（请检查网络后重试），已切换回极速算法', 3200);
            setEngineMode('cv', true);
          } else {
            showToast('识别出错，请尝试调整参数或换一张照片');
          }
        } finally {
          elDetectingPill.classList.remove('visible');
        }
      }, 16);
    });
  }

  function setEngineMode(engine, triggerDetect) {
    state.params.engine = engine === 'ai' ? 'ai' : 'cv';
    try { localStorage.setItem('wheat_engine', state.params.engine); } catch (e) {}
    syncParamsToUI();
    if (triggerDetect && state.image) {
      runDetection(true);
    }
  }

  function scheduleRedetect() {
    clearTimeout(state.detectTimer);
    state.detectTimer = setTimeout(() => {
      runDetection(true);
    }, 180);
  }

  /* ==================== UI Synchronization ==================== */

  function syncParamsToUI() {
    $('slider-sensitivity').value = state.params.sensitivity;
    $('val-sensitivity').textContent = (state.params.sensitivity > 0 ? '+' : '') + state.params.sensitivity;
    $('slider-split').value = state.params.splitStrength;
    $('val-split').textContent = state.params.splitStrength;
    $('slider-minsize').value = state.params.minSizeRatio;
    $('val-minsize').textContent = state.params.minSizeRatio + '%';

    document.querySelectorAll('#bg-mode-group .seg-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.bg === state.params.bgMode);
    });

    const isAI = state.params.engine === 'ai';
    document.querySelectorAll('#engine-mode-group .seg-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.engine === state.params.engine);
    });
    if (lblEnginePill) lblEnginePill.textContent = isAI ? '🧠 AI' : '⚡ 极速';
    if (btnEngineToggle) btnEngineToggle.classList.toggle('active', isAI);
    if (lblEngineDesc) lblEngineDesc.textContent = isAI ? 'YOLO26s 细切蒙版' : '本地极速分块';

    const td = String(state.params.tileDensity || 'auto');
    document.querySelectorAll('#tile-density-group .seg-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.density === td);
    });
    if (lblTileDensity) lblTileDensity.textContent = td === 'auto' ? '自动(默认3×3)' : `${td}×${td} 均匀细切`;

    if (btnMaskToggle) btnMaskToggle.classList.toggle('active', !!state.visual.maskCounted);
    if (toggleMaskCounted) {
      toggleMaskCounted.classList.toggle('on', !!state.visual.maskCounted);
      toggleMaskCounted.setAttribute('aria-checked', String(!!state.visual.maskCounted));
    }

    inputBatchNote.value = state.batchNote;
    inputWeightGrams.value = state.weightGrams;
    updateTGWDisplay();
  }

  function setActiveTool(tool) {
    stage.setTool(tool);
    document.querySelectorAll('.tool-btn').forEach((btn) => {
      const isMatch = btn.dataset.tool === tool;
      btn.classList.toggle('active', isMatch && tool !== 'erase');
      btn.classList.toggle('active-danger', isMatch && tool === 'erase');
    });
    elStageHint.textContent = TOOL_HINTS[tool] || '';
    if (tool === 'roi') {
      btnClearRoi.disabled = false;
    }
  }

  /* ==================== Event Bindings ==================== */

  // Home actions
  $('btn-start-camera').addEventListener('click', () => camera.open());
  $('btn-start-album').addEventListener('click', () => inputAlbumFile.click());
  $('btn-load-sample').addEventListener('click', () => {
    loadImageFromSrc('./assets/sample-wheat.jpg', {
      autoDetect: true,
      defaultNote: '烘干小麦示例样本'
    });
  });

  inputCameraFallback.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) loadImageFile(e.target.files[0]);
    e.target.value = '';
  });

  inputAlbumFile.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) loadImageFile(e.target.files[0]);
    e.target.value = '';
  });

  // Back to home
  $('btn-back-home').addEventListener('click', () => {
    elTuningSheet.classList.remove('open');
    btnToggleSheet.classList.remove('active');
    elApp.classList.remove('mode-workspace');
  });

  // Undo / Redo
  btnUndo.addEventListener('click', undo);
  btnRedo.addEventListener('click', redo);

  // Tool switcher
  document.querySelectorAll('.tool-btn').forEach((btn) => {
    btn.addEventListener('click', () => setActiveTool(btn.dataset.tool));
  });

  // Zoom controls
  $('btn-zoom-in').addEventListener('click', () => stage.zoomBy(1.3));
  $('btn-zoom-out').addEventListener('click', () => stage.zoomBy(1 / 1.3));
  $('btn-zoom-fit').addEventListener('click', () => stage.fitToView());

  // Hold to compare original photo (hide markers while pressed)
  const startCompare = (e) => {
    e.preventDefault();
    btnCompare.classList.add('holding');
    stage.setVisualOptions({ hideMarkers: true });
  };
  const endCompare = () => {
    btnCompare.classList.remove('holding');
    stage.setVisualOptions({ hideMarkers: false });
  };
  btnCompare.addEventListener('pointerdown', startCompare);
  btnCompare.addEventListener('pointerup', endCompare);
  btnCompare.addEventListener('pointerleave', endCompare);
  btnCompare.addEventListener('pointercancel', endCompare);

  // Slide-up tuning sheet toggle & tabs
  const toggleSheet = (forceState) => {
    const open = typeof forceState === 'boolean' ? forceState : !elTuningSheet.classList.contains('open');
    elTuningSheet.classList.toggle('open', open);
    btnToggleSheet.classList.toggle('active', open);
  };
  btnToggleSheet.addEventListener('click', () => toggleSheet());
  $('btn-close-sheet').addEventListener('click', () => toggleSheet(false));

  document.querySelectorAll('.sheet-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.sheet-tab').forEach((t) => t.classList.toggle('active', t === tab));
      document.querySelectorAll('.sheet-pane').forEach((p) => {
        p.classList.toggle('active', p.id === 'pane-' + tab.dataset.tab);
      });
    });
  });

  // Detection parameter controls
  document.querySelectorAll('#bg-mode-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.params.bgMode = btn.dataset.bg;
      syncParamsToUI();
      runDetection(true);
    });
  });

  $('slider-sensitivity').addEventListener('input', (e) => {
    state.params.sensitivity = parseInt(e.target.value, 10);
    $('val-sensitivity').textContent = (state.params.sensitivity > 0 ? '+' : '') + state.params.sensitivity;
    scheduleRedetect();
  });

  $('slider-split').addEventListener('input', (e) => {
    state.params.splitStrength = parseInt(e.target.value, 10);
    $('val-split').textContent = state.params.splitStrength;
    scheduleRedetect();
  });

  $('slider-minsize').addEventListener('input', (e) => {
    state.params.minSizeRatio = parseInt(e.target.value, 10);
    $('val-minsize').textContent = state.params.minSizeRatio + '%';
    scheduleRedetect();
  });

  $('btn-reset-params').addEventListener('click', () => {
    state.params.bgMode = 'auto';
    state.params.sensitivity = 0;
    state.params.splitStrength = 55;
    state.params.minSizeRatio = 28;
    syncParamsToUI();
    runDetection(true);
  });

  $('btn-redetect').addEventListener('click', () => runDetection(true));

  // Visual style controls
  $('toggle-numbers').addEventListener('click', (e) => {
    state.visual.showNumbers = !state.visual.showNumbers;
    e.currentTarget.classList.toggle('on', state.visual.showNumbers);
    e.currentTarget.setAttribute('aria-checked', String(state.visual.showNumbers));
    stage.setVisualOptions({ showNumbers: state.visual.showNumbers });
  });

  $('slider-markersize').addEventListener('input', (e) => {
    state.visual.markerScale = parseFloat(e.target.value);
    $('val-markersize').textContent = state.visual.markerScale.toFixed(2) + 'x';
    stage.setVisualOptions({ markerScale: state.visual.markerScale });
  });

  document.querySelectorAll('#theme-swatches .swatch-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.visual.themeKey = btn.dataset.theme;
      document.querySelectorAll('#theme-swatches .swatch-btn').forEach((b) => b.classList.toggle('active', b === btn));
      stage.setVisualOptions({ themeKey: state.visual.themeKey });
    });
  });

  btnClearRoi.addEventListener('click', () => {
    stage.clearRoi();
    btnClearRoi.disabled = true;
    if (stage.tool === 'roi') setActiveTool('smart');
    showToast('已恢复全图计数区域');
  });

  $('btn-clear-all-points').addEventListener('click', () => {
    if (state.points.length === 0) return;
    pushUndoSnapshot();
    state.manualRemovedCount += state.points.filter((p) => p.source !== 'manual').length;
    state.manualAddedCount = 0;
    state.points = [];
    stage.setPoints(state.points);
    updateCountHud(true);
    showToast('已清空所有标记（可随时撤销）');
  });

  // Batch Note & Weight inputs
  inputBatchNote.addEventListener('input', (e) => {
    state.batchNote = e.target.value;
  });

  inputWeightGrams.addEventListener('input', (e) => {
    state.weightGrams = e.target.value;
    updateTGWDisplay();
  });

  /* ==================== Save & Export ==================== */

  $('btn-save-record').addEventListener('click', async () => {
    if (!state.image) return;
    try {
      const imageDataUrl = window.WheatStorage.compressImageForStorage(state.image, 1280, 0.85);
      const thumbDataUrl = window.WheatStorage.compressImageForStorage(state.image, 240, 0.72);
      const saved = await window.WheatStorage.saveRecord({
        id: state.currentRecordId,
        note: state.batchNote.trim() || `烘干小麦批次`,
        totalCount: state.points.length,
        autoInitialCount: state.autoInitialCount,
        manualAdded: state.manualAddedCount,
        manualRemoved: state.manualRemovedCount,
        weightGrams: parseFloat(state.weightGrams) || 0,
        medianRadiusNorm: state.medianRadiusNorm,
        params: Object.assign({}, state.params),
        points: clonePoints(state.points),
        imageDataUrl,
        thumbDataUrl
      });
      state.currentRecordId = saved.id;
      showToast(`已保存到本地记录（${saved.totalCount} 粒）`);
    } catch (err) {
      console.error('Save failed:', err);
      showToast('保存失败，请检查浏览器存储空间');
    }
  });

  $('btn-export-img').addEventListener('click', async () => {
    if (!state.image) return;
    const w = parseFloat(state.weightGrams);
    const n = state.points.length;
    const tgw = (w > 0 && n > 0) ? ((w / n) * 1000).toFixed(2) : null;

    const blob = await stage.exportAnnotatedImage({
      note: state.batchNote.trim(),
      tgw
    });
    if (!blob) return;

    const filename = `wheat_count_${n}_${Date.now()}.jpg`;
    const file = new File([blob], filename, { type: 'image/jpeg' });

    // Prefer native share sheet on mobile when supported
    if (navigator.canShare && navigator.canShare({ files: [file] }) && /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent)) {
      try {
        await navigator.share({
          title: `烘干小麦计数：${n} 粒`,
          files: [file]
        });
        showToast('已调用系统分享保存结果图');
        return;
      } catch (err) {
        if (err && err.name === 'AbortError') return;
      }
    }

    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast('已导出带标记的高清结果图');
  });

  /* ==================== History Drawer ==================== */

  const elHistoryDrawer = $('history-drawer');
  const elHistoryList = $('history-list');
  const elHistorySummary = $('history-summary');

  function formatTime(ts) {
    const d = new Date(ts);
    const pad = (x) => String(x).padStart(2, '0');
    return `${d.getMonth() + 1}/${d.getDate()} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  async function refreshHistoryDrawer() {
    const records = await window.WheatStorage.listRecords();
    const totalSum = records.reduce((acc, r) => acc + (r.totalCount || 0), 0);
    elHistorySummary.innerHTML = `<span>共 ${records.length} 条记录</span><span>累计 <strong>${totalSum}</strong> 粒</span>`;

    if (records.length === 0) {
      elHistoryList.innerHTML = '<div class="history-empty">暂无保存记录<br />完成点数后点击「保存批次」即可离线存档</div>';
      return;
    }

    elHistoryList.innerHTML = '';
    records.forEach((rec) => {
      const card = document.createElement('div');
      card.className = 'record-card';

      const tgwStr = (rec.weightGrams > 0 && rec.totalCount > 0)
        ? ` · 千粒重 ${((rec.weightGrams / rec.totalCount) * 1000).toFixed(1)}g`
        : '';
      const diffStr = (rec.manualAdded || rec.manualRemoved)
        ? `修正 +${rec.manualAdded || 0}/-${rec.manualRemoved || 0}`
        : '全自动';

      card.innerHTML = `
        <img class="record-thumb" src="${rec.thumbDataUrl || ''}" alt="批次缩略图" />
        <div class="record-info">
          <div class="record-head">
            <span class="record-count">${rec.totalCount} 粒</span>
            <span class="record-time">${formatTime(rec.updatedAt || rec.createdAt)}</span>
          </div>
          <div class="record-note"></div>
          <div class="record-meta">${diffStr}${tgwStr}</div>
        </div>
        <div class="record-actions">
          <button class="record-btn open">继续修正</button>
          <button class="record-btn del">删除</button>
        </div>
      `;
      card.querySelector('.record-note').textContent = rec.note || '烘干小麦批次';

      card.querySelector('.record-btn.open').addEventListener('click', () => {
        elHistoryDrawer.classList.remove('open');
        loadImageFromSrc(rec.imageDataUrl, {
          recordId: rec.id,
          restoreRecord: rec
        });
      });

      card.querySelector('.record-btn.del').addEventListener('click', async () => {
        await window.WheatStorage.deleteRecord(rec.id);
        if (state.currentRecordId === rec.id) state.currentRecordId = null;
        await refreshHistoryDrawer();
        showToast('已删除该条记录');
      });

      elHistoryList.appendChild(card);
    });
  }

  $('btn-open-history').addEventListener('click', async () => {
    await refreshHistoryDrawer();
    elHistoryDrawer.classList.add('open');
  });

  $('btn-close-history').addEventListener('click', () => {
    elHistoryDrawer.classList.remove('open');
  });

  elHistoryDrawer.addEventListener('click', (e) => {
    if (e.target === elHistoryDrawer) elHistoryDrawer.classList.remove('open');
  });

  $('btn-export-csv').addEventListener('click', async () => {
    const records = await window.WheatStorage.listRecords();
    if (records.length === 0) {
      showToast('暂无可导出的历史记录');
      return;
    }
    const csv = window.WheatStorage.exportRecordsToCSV(records);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `wheat_records_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast(`已导出 ${records.length} 条记录 CSV`);
  });

  $('btn-clear-history').addEventListener('click', async () => {
    const records = await window.WheatStorage.listRecords();
    if (records.length === 0) return;
    if (!window.confirm(`确定清空全部 ${records.length} 条本地历史记录吗？`)) return;
    await window.WheatStorage.clearAllRecords();
    state.currentRecordId = null;
    await refreshHistoryDrawer();
    showToast('已清空本地历史记录');
  });

  /* ==================== Drag-Drop, Paste & Keyboard Shortcuts ==================== */

  const elDropOverlay = $('drop-overlay');
  let dragDepth = 0;

  window.addEventListener('dragenter', (e) => {
    if (e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files')) {
      dragDepth++;
      elDropOverlay.classList.add('visible');
    }
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) elDropOverlay.classList.remove('visible');
  });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    elDropOverlay.classList.remove('visible');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      loadImageFile(e.dataTransfer.files[0]);
    }
  });

  window.addEventListener('paste', (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (let i = 0; i < items.length; i++) {
      if (items[i].type.startsWith('image/')) {
        const file = items[i].getAsFile();
        if (file) {
          loadImageFile(file);
          break;
        }
      }
    }
  });

  btnTileReview.addEventListener('click', () => {
    if (state.tileReview.active) stopTileReview(true);
    else startTileReview();
  });

  btnTilePrev.addEventListener('click', () => {
    if (state.tileReview.index > 0) {
      state.tileReview.index--;
      focusCurrentReviewTile();
    }
  });

  btnTileNext.addEventListener('click', () => {
    if (state.tileReview.index < state.tileReview.tiles.length - 1) {
      state.tileReview.index++;
      focusCurrentReviewTile();
    }
  });

  btnTileExit.addEventListener('click', () => stopTileReview(true));

  if (btnEngineToggle) {
    btnEngineToggle.addEventListener('click', () => {
      const next = state.params.engine === 'ai' ? 'cv' : 'ai';
      setEngineMode(next, true);
    });
  }

  function setMaskCounted(on) {
    state.visual.maskCounted = !!on;
    stage.setVisualOptions({ maskCounted: state.visual.maskCounted });
    syncParamsToUI();
    showToast(state.visual.maskCounted ? '已开启蒙版涂色：已计数麦粒被遮罩，漏检一眼现形' : '已关闭蒙版涂色', 1800);
  }

  if (btnMaskToggle) {
    btnMaskToggle.addEventListener('click', () => setMaskCounted(!state.visual.maskCounted));
  }
  if (toggleMaskCounted) {
    toggleMaskCounted.addEventListener('click', () => setMaskCounted(!state.visual.maskCounted));
  }

  document.querySelectorAll('#engine-mode-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      setEngineMode(btn.dataset.engine, true);
    });
  });

  document.querySelectorAll('#tile-density-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.params.tileDensity = btn.dataset.density;
      syncParamsToUI();
      if (state.image) runDetection(true);
    });
  });

  window.addEventListener('keydown', (e) => {
    if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
    if (!elApp.classList.contains('mode-workspace')) return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      redo();
      return;
    }
    if (e.key === '1') setActiveTool('smart');
    else if (e.key === '2') setActiveTool('add');
    else if (e.key === '3') setActiveTool('erase');
    else if (e.key === '4') setActiveTool('pan');
    else if (e.key === '5') setActiveTool('roi');
  });

  /* ==================== PWA Install Prompt & Service Worker ==================== */

  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    state.deferredInstallPrompt = e;
    $('pwa-install-banner').classList.add('visible');
  });

  $('btn-install-pwa').addEventListener('click', async () => {
    if (!state.deferredInstallPrompt) return;
    state.deferredInstallPrompt.prompt();
    const res = await state.deferredInstallPrompt.userChoice;
    if (res && res.outcome === 'accepted') {
      $('pwa-install-banner').classList.remove('visible');
      showToast('已添加到桌面，支持全屏离线使用');
    }
    state.deferredInstallPrompt = null;
  });

  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('./sw.js').catch((err) => {
        console.warn('ServiceWorker registration skipped:', err);
      });
    });
  }
})();
