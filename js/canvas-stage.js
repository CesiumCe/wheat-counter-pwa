/**
 * Interactive Counting Canvas Stage
 * Supports:
 * - High-DPI crisp rendering of image + counting markers + ROI frame
 * - Two-finger pinch-zoom & pan on mobile; mouse wheel zoom & drag/space-drag pan on desktop
 * - Manual correction tools:
 *     'smart' : tap empty grain => +1 manual dot, tap existing dot => -1 remove dot
 *     'add'   : always +1 manual dot
 *     'erase' : tap or drag-swipe to erase false positives quickly
 *     'pan'   : drag viewport without modifying markers
 *     'roi'   : drag edges/corners of counting region frame
 * - Full-resolution annotated PNG/JPEG export with count watermark
 */
(function (global) {
  'use strict';

  const MARKER_THEMES = {
    emerald: { fill: '#10e5b2', manualFill: '#ff9e2c', text: '#091a14', ring: '#091410' },
    coral:   { fill: '#ff6448', manualFill: '#34e0ff', text: '#ffffff', ring: '#1a0a06' },
    magenta: { fill: '#ff48b0', manualFill: '#ffd43b', text: '#ffffff', ring: '#1a0612' },
    amber:   { fill: '#ffd13b', manualFill: '#22e3b3', text: '#1a1204', ring: '#1a1304' }
  };

  class CountingStage {
    constructor(canvas, container, callbacks) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.container = container;
      this.cb = callbacks || {};

      this.image = null;
      this.imgW = 0;
      this.imgH = 0;

      // View transform: screenX = imgX * scale + offsetX
      this.scale = 1;
      this.minScale = 0.2;
      this.maxScale = 12;
      this.offsetX = 0;
      this.offsetY = 0;
      this.fitScale = 1;

      // Data & visual state
      this.points = [];
      this.tool = 'smart'; // 'smart' | 'add' | 'erase' | 'pan' | 'roi'
      this.showNumbers = true;
      this.markerScale = 1.0; // 0.6..1.8
      this.themeKey = 'emerald';
      this.hideMarkers = false;
      this.maskCounted = false; // Paint-over mask on counted grains to prevent double-counting across tiles
      this.medianRadiusNorm = 0.016;

      // Optional ROI frame in normalized image coords { x, y, w, h }
      this.roi = null;
      this.roiHandle = null;

      // Optional Tile-by-Tile Review focus { rect: {x,y,w,h}, grid: {xCuts,yCuts} }
      this.tileFocus = null;

      // Subtle tap ripple feedback
      this.ripples = [];
      this.eraserCursor = null;

      // Pointer tracking for multi-touch pinch/pan + single pointer gestures
      this.pointers = new Map();
      this.pinchStart = null;
      this.gesture = null;
      this.spaceDown = false;
      this.rafPending = false;
      this.eraseBatchModified = false;

      this._bindEvents();
      this.resize();
    }

    setImage(img) {
      this.image = img;
      this.imgW = img.naturalWidth || img.width;
      this.imgH = img.naturalHeight || img.height;
      this.roi = null;
      this.resize();
      this.fitToView();
    }

    setPoints(points, medianRadiusNorm) {
      this.points = points || [];
      if (medianRadiusNorm) this.medianRadiusNorm = medianRadiusNorm;
      this.requestRender();
    }

    setTool(tool) {
      this.tool = tool;
      if (tool === 'roi' && !this.roi) {
        this.roi = { x: 0.08, y: 0.08, w: 0.84, h: 0.84 };
        if (this.cb.onRoiChange) this.cb.onRoiChange(this.roi, false);
      }
      this.container.classList.toggle('tool-pan', tool === 'pan');
      this.container.classList.toggle('tool-erase', tool === 'erase');
      this.eraserCursor = null;
      this.requestRender();
    }

    clearRoi() {
      this.roi = null;
      if (this.cb.onRoiChange) this.cb.onRoiChange(null, true);
      this.requestRender();
    }

    setTileFocus(rect, grid) {
      this.tileFocus = rect ? { rect, grid } : null;
      if (rect) {
        this.focusNormRect(rect);
      } else {
        this.fitToView();
      }
      this.requestRender();
    }

    focusNormRect(rect) {
      if (!this.image || !rect) return;
      this.resize();
      const pad = 28;
      const availW = Math.max(60, this.viewW - pad * 2);
      const availH = Math.max(60, this.viewH - pad * 2 - 42);
      const rectW = Math.max(10, rect.w * this.imgW);
      const rectH = Math.max(10, rect.h * this.imgH);
      const targetScale = Math.min(availW / rectW, availH / rectH) * 0.90;
      this.scale = Math.max(this.minScale, Math.min(this.maxScale, targetScale));
      const cx = (rect.x + rect.w / 2) * this.imgW;
      const cy = (rect.y + rect.h / 2) * this.imgH;
      this.offsetX = this.viewW / 2 - cx * this.scale;
      this.offsetY = this.viewH / 2 - cy * this.scale;
      this._clampPan();
      this._notifyZoom();
      this.requestRender();
    }

    setVisualOptions(opts) {
      if (typeof opts.showNumbers === 'boolean') this.showNumbers = opts.showNumbers;
      if (typeof opts.markerScale === 'number') this.markerScale = opts.markerScale;
      if (opts.themeKey && MARKER_THEMES[opts.themeKey]) this.themeKey = opts.themeKey;
      if (typeof opts.hideMarkers === 'boolean') this.hideMarkers = opts.hideMarkers;
      if (typeof opts.maskCounted === 'boolean') this.maskCounted = opts.maskCounted;
      this.requestRender();
    }

    resize() {
      const rect = this.container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const cw = Math.max(1, Math.floor(rect.width));
      const ch = Math.max(1, Math.floor(rect.height));
      if (this.canvas.width !== Math.floor(cw * dpr) || this.canvas.height !== Math.floor(ch * dpr)) {
        this.canvas.width = Math.floor(cw * dpr);
        this.canvas.height = Math.floor(ch * dpr);
      }
      this.viewW = cw;
      this.viewH = ch;
      this.dpr = dpr;

      if (this.image) {
        const pad = 20;
        const availW = Math.max(40, cw - pad * 2);
        const availH = Math.max(40, ch - pad * 2);
        this.fitScale = Math.min(availW / this.imgW, availH / this.imgH);
        this.minScale = this.fitScale * 0.65;
        this.maxScale = this.fitScale * 8.5;
      }
      this.requestRender();
    }

    fitToView() {
      if (!this.image) return;
      this.resize();
      this.scale = this.fitScale;
      this.offsetX = (this.viewW - this.imgW * this.scale) / 2;
      this.offsetY = (this.viewH - this.imgH * this.scale) / 2;
      this._notifyZoom();
      this.requestRender();
    }

    zoomBy(factor, cx, cy) {
      if (!this.image) return;
      const centerX = cx != null ? cx : this.viewW / 2;
      const centerY = cy != null ? cy : this.viewH / 2;
      const nextScale = Math.max(this.minScale, Math.min(this.maxScale, this.scale * factor));
      const ratio = nextScale / this.scale;
      this.offsetX = centerX - (centerX - this.offsetX) * ratio;
      this.offsetY = centerY - (centerY - this.offsetY) * ratio;
      this.scale = nextScale;
      this._clampPan();
      this._notifyZoom();
      this.requestRender();
    }

    _notifyZoom() {
      if (this.cb.onZoomChange && this.fitScale > 0) {
        this.cb.onZoomChange(this.scale / this.fitScale);
      }
    }

    _clampPan() {
      const dispW = this.imgW * this.scale;
      const dispH = this.imgH * this.scale;
      const margin = 80;
      if (dispW <= this.viewW) {
        this.offsetX = (this.viewW - dispW) / 2;
      } else {
        this.offsetX = Math.min(margin, Math.max(this.viewW - dispW - margin, this.offsetX));
      }
      if (dispH <= this.viewH) {
        this.offsetY = (this.viewH - dispH) / 2;
      } else {
        this.offsetY = Math.min(margin, Math.max(this.viewH - dispH - margin, this.offsetY));
      }
    }

    screenToImgNorm(sx, sy) {
      const ix = (sx - this.offsetX) / this.scale;
      const iy = (sy - this.offsetY) / this.scale;
      return {
        nx: ix / this.imgW,
        ny: iy / this.imgH,
        inside: ix >= 0 && iy >= 0 && ix <= this.imgW && iy <= this.imgH
      };
    }

    imgNormToScreen(nx, ny) {
      return {
        sx: nx * this.imgW * this.scale + this.offsetX,
        sy: ny * this.imgH * this.scale + this.offsetY
      };
    }

    /**
     * Compute current on-screen visual radius for markers.
     */
    getMarkerScreenRadius() {
      const diag = Math.hypot(this.imgW, this.imgH) * this.scale;
      const densityFactor = this.points.length > 160 ? 0.46 : 0.56;
      const base = Math.max(5.2, Math.min(20, diag * this.medianRadiusNorm * densityFactor));
      return Math.max(4.8, Math.min(26, base * this.markerScale));
    }

    /**
     * Find closest marker within hit radius (screen pixels).
     */
    findHitPointIndex(sx, sy, extraRadius) {
      const hitR = Math.max(18, this.getMarkerScreenRadius() * 1.45) + (extraRadius || 0);
      let bestIdx = -1;
      let bestDist = hitR;
      for (let i = 0; i < this.points.length; i++) {
        const p = this.points[i];
        const pos = this.imgNormToScreen(p.x, p.y);
        const d = Math.hypot(pos.sx - sx, pos.sy - sy);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      return bestIdx;
    }

    _spawnRipple(nx, ny, color) {
      this.ripples.push({ nx, ny, color, start: performance.now(), duration: 340 });
      this.requestRender();
    }

    /* ==================== Pointer & Gesture Handling ==================== */

    _bindEvents() {
      const el = this.canvas;
      el.addEventListener('pointerdown', (e) => this._onPointerDown(e));
      el.addEventListener('pointermove', (e) => this._onPointerMove(e));
      el.addEventListener('pointerup', (e) => this._onPointerUp(e));
      el.addEventListener('pointercancel', (e) => this._onPointerUp(e));

      el.addEventListener('wheel', (e) => {
        if (!this.image) return;
        e.preventDefault();
        const rect = el.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
        this.zoomBy(factor, sx, sy);
      }, { passive: false });

      el.addEventListener('contextmenu', (e) => e.preventDefault());

      window.addEventListener('resize', () => this.resize());
      window.addEventListener('keydown', (e) => {
        if (e.code === 'Space' && !e.repeat && document.activeElement.tagName !== 'INPUT') {
          this.spaceDown = true;
          this.container.classList.add('tool-pan');
        }
      });
      window.addEventListener('keyup', (e) => {
        if (e.code === 'Space') {
          this.spaceDown = false;
          if (this.tool !== 'pan') this.container.classList.remove('tool-pan');
        }
      });
    }

    _localPos(e) {
      const rect = this.canvas.getBoundingClientRect();
      return { sx: e.clientX - rect.left, sy: e.clientY - rect.top };
    }

    _hitTestRoi(sx, sy) {
      if (!this.roi) return null;
      const tl = this.imgNormToScreen(this.roi.x, this.roi.y);
      const br = this.imgNormToScreen(this.roi.x + this.roi.w, this.roi.y + this.roi.h);
      const thr = 22;
      const nearL = Math.abs(sx - tl.sx) < thr;
      const nearR = Math.abs(sx - br.sx) < thr;
      const nearT = Math.abs(sy - tl.sy) < thr;
      const nearB = Math.abs(sy - br.sy) < thr;

      if (nearL && nearT) return 'tl';
      if (nearR && nearT) return 'tr';
      if (nearL && nearB) return 'bl';
      if (nearR && nearB) return 'br';
      if (nearL && sy > tl.sy && sy < br.sy) return 'l';
      if (nearR && sy > tl.sy && sy < br.sy) return 'r';
      if (nearT && sx > tl.sx && sx < br.sx) return 't';
      if (nearB && sx > tl.sx && sx < br.sx) return 'b';
      if (sx > tl.sx && sx < br.sx && sy > tl.sy && sy < br.sy) return 'move';
      return null;
    }

    _onPointerDown(e) {
      if (!this.image) return;
      this.canvas.setPointerCapture(e.pointerId);
      const pos = this._localPos(e);
      this.pointers.set(e.pointerId, pos);

      // Multi-touch pinch/pan
      if (this.pointers.size === 2) {
        const pts = Array.from(this.pointers.values());
        this.gesture = null;
        this.pinchStart = {
          dist: Math.hypot(pts[1].sx - pts[0].sx, pts[1].sy - pts[0].sy) || 1,
          midX: (pts[0].sx + pts[1].sx) / 2,
          midY: (pts[0].sy + pts[1].sy) / 2,
          scale: this.scale,
          offsetX: this.offsetX,
          offsetY: this.offsetY
        };
        return;
      }

      if (this.pointers.size > 2) return;

      // Middle mouse, right mouse, space+drag, or Pan tool => pan
      const isPanAction = this.tool === 'pan' || this.spaceDown || e.button === 1 || e.button === 2;
      if (isPanAction) {
        this.gesture = {
          type: 'pan',
          startX: pos.sx,
          startY: pos.sy,
          origOffX: this.offsetX,
          origOffY: this.offsetY
        };
        this.container.classList.add('dragging');
        return;
      }

      // ROI resize/move
      if (this.tool === 'roi') {
        const handle = this._hitTestRoi(pos.sx, pos.sy);
        if (handle) {
          this.gesture = {
            type: 'roi',
            handle,
            startNorm: this.screenToImgNorm(pos.sx, pos.sy),
            origRoi: Object.assign({}, this.roi)
          };
          return;
        }
        // Drag outside ROI pans view
        this.gesture = {
          type: 'pan',
          startX: pos.sx,
          startY: pos.sy,
          origOffX: this.offsetX,
          origOffY: this.offsetY
        };
        return;
      }

      // Sweep Eraser tool
      if (this.tool === 'erase') {
        this.gesture = { type: 'erase', startX: pos.sx, startY: pos.sy };
        this.eraserCursor = pos;
        this.eraseBatchModified = false;
        this._eraseAt(pos.sx, pos.sy);
        this.requestRender();
        return;
      }

      // Smart (+/-) or Add tool: start potential tap (promote to pan if dragged > 10px)
      this.gesture = {
        type: 'tap-or-pan',
        startX: pos.sx,
        startY: pos.sy,
        origOffX: this.offsetX,
        origOffY: this.offsetY,
        moved: false
      };
    }

    _onPointerMove(e) {
      if (!this.image) return;
      const pos = this._localPos(e);

      if (this.tool === 'erase' && this.pointers.size === 0) {
        this.eraserCursor = pos;
        this.requestRender();
      }

      if (!this.pointers.has(e.pointerId)) return;
      this.pointers.set(e.pointerId, pos);

      // Pinch zoom & 2-finger pan
      if (this.pointers.size === 2 && this.pinchStart) {
        const pts = Array.from(this.pointers.values());
        const curDist = Math.hypot(pts[1].sx - pts[0].sx, pts[1].sy - pts[0].sy) || 1;
        const curMidX = (pts[0].sx + pts[1].sx) / 2;
        const curMidY = (pts[0].sy + pts[1].sy) / 2;

        const nextScale = Math.max(
          this.minScale,
          Math.min(this.maxScale, this.pinchStart.scale * (curDist / this.pinchStart.dist))
        );
        const ratio = nextScale / this.pinchStart.scale;
        this.scale = nextScale;
        this.offsetX = curMidX - (this.pinchStart.midX - this.pinchStart.offsetX) * ratio;
        this.offsetY = curMidY - (this.pinchStart.midY - this.pinchStart.offsetY) * ratio;
        this._clampPan();
        this._notifyZoom();
        this.requestRender();
        return;
      }

      if (!this.gesture) return;

      if (this.gesture.type === 'pan') {
        this.offsetX = this.gesture.origOffX + (pos.sx - this.gesture.startX);
        this.offsetY = this.gesture.origOffY + (pos.sy - this.gesture.startY);
        this._clampPan();
        this.requestRender();
      } else if (this.gesture.type === 'tap-or-pan') {
        const dist = Math.hypot(pos.sx - this.gesture.startX, pos.sy - this.gesture.startY);
        if (dist > 9) {
          this.gesture.moved = true;
          this.offsetX = this.gesture.origOffX + (pos.sx - this.gesture.startX);
          this.offsetY = this.gesture.origOffY + (pos.sy - this.gesture.startY);
          this._clampPan();
          this.requestRender();
        }
      } else if (this.gesture.type === 'erase') {
        this.eraserCursor = pos;
        this._eraseAt(pos.sx, pos.sy);
        this.requestRender();
      } else if (this.gesture.type === 'roi') {
        this._updateRoiDrag(pos);
      }
    }

    _onPointerUp(e) {
      const pos = this._localPos(e);
      this.pointers.delete(e.pointerId);

      if (this.pointers.size < 2) {
        this.pinchStart = null;
      }

      if (this.pointers.size === 0 && this.gesture) {
        const g = this.gesture;
        this.gesture = null;
        this.container.classList.remove('dragging');

        if (g.type === 'tap-or-pan' && !g.moved) {
          this._handleTapAction(pos.sx, pos.sy);
        } else if (g.type === 'erase') {
          this.eraserCursor = null;
          if (this.eraseBatchModified && this.cb.onEraseBatchEnd) {
            this.cb.onEraseBatchEnd();
          }
          this.eraseBatchModified = false;
          this.requestRender();
        } else if (g.type === 'roi') {
          if (this.cb.onRoiChange) this.cb.onRoiChange(this.roi, true);
        }
      }
    }

    _handleTapAction(sx, sy) {
      const norm = this.screenToImgNorm(sx, sy);
      if (!norm.inside) return;

      if (this.tool === 'smart') {
        const hitIdx = this.findHitPointIndex(sx, sy, 2);
        if (hitIdx >= 0) {
          const removed = this.points[hitIdx];
          this._spawnRipple(removed.x, removed.y, '#f06d4f');
          if (this.cb.onRemovePoint) this.cb.onRemovePoint(hitIdx);
        } else {
          this._spawnRipple(norm.nx, norm.ny, '#2dd4a8');
          if (this.cb.onAddPoint) this.cb.onAddPoint(norm.nx, norm.ny);
        }
      } else if (this.tool === 'add') {
        this._spawnRipple(norm.nx, norm.ny, '#2dd4a8');
        if (this.cb.onAddPoint) this.cb.onAddPoint(norm.nx, norm.ny);
      }
    }

    _eraseAt(sx, sy) {
      const eraserRadius = 24;
      const toRemove = [];
      for (let i = 0; i < this.points.length; i++) {
        const p = this.points[i];
        const pos = this.imgNormToScreen(p.x, p.y);
        if (Math.hypot(pos.sx - sx, pos.sy - sy) <= eraserRadius) {
          toRemove.push(i);
        }
      }
      if (toRemove.length > 0) {
        if (!this.eraseBatchModified && this.cb.onEraseBatchStart) {
          this.cb.onEraseBatchStart();
        }
        this.eraseBatchModified = true;
        for (let k = toRemove.length - 1; k >= 0; k--) {
          const removed = this.points[toRemove[k]];
          this._spawnRipple(removed.x, removed.y, '#f06d4f');
        }
        if (this.cb.onRemoveIndices) {
          this.cb.onRemoveIndices(toRemove);
        }
      }
    }

    _updateRoiDrag(pos) {
      const g = this.gesture;
      const cur = this.screenToImgNorm(pos.sx, pos.sy);
      const dx = cur.nx - g.startNorm.nx;
      const dy = cur.ny - g.startNorm.ny;
      const o = g.origRoi;
      const minSize = 0.08;
      let x = o.x, y = o.y, w = o.w, h = o.h;

      if (g.handle === 'move') {
        x = Math.max(0, Math.min(1 - o.w, o.x + dx));
        y = Math.max(0, Math.min(1 - o.h, o.y + dy));
      } else {
        if (g.handle.includes('l')) {
          const nx = Math.max(0, Math.min(o.x + o.w - minSize, o.x + dx));
          w = (o.x + o.w) - nx;
          x = nx;
        }
        if (g.handle.includes('r')) {
          w = Math.max(minSize, Math.min(1 - o.x, o.w + dx));
        }
        if (g.handle.includes('t')) {
          const ny = Math.max(0, Math.min(o.y + o.h - minSize, o.y + dy));
          h = (o.y + o.h) - ny;
          y = ny;
        }
        if (g.handle.includes('b')) {
          h = Math.max(minSize, Math.min(1 - o.y, o.h + dy));
        }
      }

      this.roi = { x, y, w, h };
      if (this.cb.onRoiChange) this.cb.onRoiChange(this.roi, false);
      this.requestRender();
    }

    /* ==================== Rendering ==================== */

    requestRender() {
      if (this.rafPending) return;
      this.rafPending = true;
      requestAnimationFrame(() => {
        this.rafPending = false;
        this.render();
      });
    }

    render() {
      const ctx = this.ctx;
      const dpr = this.dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, this.viewW, this.viewH);

      if (!this.image) return;

      // Draw photo
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(
        this.image,
        this.offsetX,
        this.offsetY,
        this.imgW * this.scale,
        this.imgH * this.scale
      );
      ctx.restore();

      // Draw ROI overlay if active (hidden during tile-focus to avoid double dimming)
      if (this.roi && !this.tileFocus) {
        this._drawRoiOverlay(ctx);
      }

      // Draw Tile-by-Tile Review focus overlay if active
      if (this.tileFocus) {
        this._drawTileFocusOverlay(ctx);
      }

      // Draw grain markers (unless user is holding "Compare Original")
      if (!this.hideMarkers && this.points.length > 0) {
        this._drawMarkers(ctx);
      }

      // Draw tap ripple animations
      if (this.ripples.length > 0) {
        const now = performance.now();
        let anyActive = false;
        for (let i = this.ripples.length - 1; i >= 0; i--) {
          const rp = this.ripples[i];
          const t = (now - rp.start) / rp.duration;
          if (t >= 1) {
            this.ripples.splice(i, 1);
            continue;
          }
          anyActive = true;
          const pos = this.imgNormToScreen(rp.nx, rp.ny);
          const rad = 8 + t * 28;
          ctx.save();
          ctx.beginPath();
          ctx.arc(pos.sx, pos.sy, rad, 0, Math.PI * 2);
          ctx.strokeStyle = rp.color;
          ctx.globalAlpha = 1 - t;
          ctx.lineWidth = 2.5;
          ctx.stroke();
          ctx.restore();
        }
        if (anyActive) this.requestRender();
      }

      // Draw eraser cursor ring
      if (this.tool === 'erase' && this.eraserCursor) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(this.eraserCursor.sx, this.eraserCursor.sy, 24, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(240, 109, 79, 0.16)';
        ctx.fill();
        ctx.strokeStyle = '#f06d4f';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();
      }
    }

    _drawMarkers(ctx) {
      const theme = MARKER_THEMES[this.themeKey] || MARKER_THEMES.emerald;
      const r = this.getMarkerScreenRadius();
      const showNums = this.showNumbers && r >= 7;
      const fontSize = Math.max(8, Math.round(r * (this.points.length >= 100 ? 0.92 : 1.05)));

      ctx.save();
      if (showNums) {
        ctx.font = `700 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
      }

      for (let i = 0; i < this.points.length; i++) {
        const p = this.points[i];
        const pos = this.imgNormToScreen(p.x, p.y);

        // Frustum cull offscreen markers
        if (pos.sx < -30 || pos.sx > this.viewW + 30 || pos.sy < -30 || pos.sy > this.viewH + 30) {
          continue;
        }

        const isManual = p.source === 'manual';

        // Optional Counted-Grain Paint Mask: covers already-counted grains solidly so
        // adjacent tiles keep edge paint intact (zero double-counting) and missed grains pop out!
        if (this.maskCounted) {
          const rx = p.wNorm ? Math.max(r * 1.15, p.wNorm * this.imgW * this.scale * 0.54) : r * 1.35;
          const ry = p.hNorm ? Math.max(r * 1.15, p.hNorm * this.imgH * this.scale * 0.54) : r * 1.35;
          ctx.beginPath();
          ctx.ellipse(pos.sx, pos.sy, rx, ry, 0, 0, Math.PI * 2);
          ctx.globalAlpha = 0.92;
          ctx.fillStyle = isManual ? '#c97218' : '#1b5e54';
          ctx.fill();
          ctx.globalAlpha = 1.0;
          ctx.lineWidth = 1.4;
          ctx.strokeStyle = isManual ? '#ffd699' : '#5ef2d6';
          ctx.stroke();

          if (showNums) {
            ctx.fillStyle = '#ffffff';
            ctx.fillText(String(i + 1), pos.sx, pos.sy + 0.5);
          }
          continue;
        }

        // Crisp dark outline + slightly translucent fill so underlying dense grains stay visible
        ctx.beginPath();
        ctx.arc(pos.sx, pos.sy, r, 0, Math.PI * 2);
        ctx.globalAlpha = isManual ? 0.92 : 0.82;
        ctx.fillStyle = isManual ? theme.manualFill : theme.fill;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.lineWidth = isManual ? 2.0 : 1.4;
        ctx.strokeStyle = isManual ? '#ffffff' : theme.ring;
        ctx.stroke();

        // Subtle outer halo on manually added points so corrections stand out clearly
        if (isManual) {
          ctx.beginPath();
          ctx.arc(pos.sx, pos.sy, r + 2.5, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }

        if (showNums) {
          ctx.fillStyle = isManual ? '#14120c' : theme.text;
          ctx.fillText(String(i + 1), pos.sx, pos.sy + 0.5);
        }
      }
      ctx.restore();
    }

    _drawTileFocusOverlay(ctx) {
      const { rect, grid } = this.tileFocus;
      const tl = this.imgNormToScreen(rect.x, rect.y);
      const br = this.imgNormToScreen(rect.x + rect.w, rect.y + rect.h);
      const imgTL = this.imgNormToScreen(0, 0);
      const imgBR = this.imgNormToScreen(1, 1);
      const rw = br.sx - tl.sx;
      const rh = br.sy - tl.sy;

      ctx.save();
      // Dim everything outside the active tile so the eye locks onto this block
      ctx.fillStyle = 'rgba(0, 0, 0, 0.62)';
      ctx.beginPath();
      ctx.rect(imgTL.sx, imgTL.sy, imgBR.sx - imgTL.sx, imgBR.sy - imgTL.sy);
      ctx.rect(tl.sx, tl.sy, rw, rh);
      ctx.fill('evenodd');

      // Subtle dashed lines showing the rest of the content-aware grid
      if (grid && grid.xCuts && grid.yCuts) {
        const gx0 = this.imgNormToScreen(grid.xCuts[0], grid.yCuts[0]);
        const gx1 = this.imgNormToScreen(grid.xCuts[grid.xCuts.length - 1], grid.yCuts[grid.yCuts.length - 1]);
        ctx.strokeStyle = 'rgba(229, 169, 59, 0.28)';
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);
        for (let i = 0; i < grid.xCuts.length; i++) {
          const p = this.imgNormToScreen(grid.xCuts[i], 0);
          ctx.beginPath();
          ctx.moveTo(p.sx, gx0.sy);
          ctx.lineTo(p.sx, gx1.sy);
          ctx.stroke();
        }
        for (let j = 0; j < grid.yCuts.length; j++) {
          const p = this.imgNormToScreen(0, grid.yCuts[j]);
          ctx.beginPath();
          ctx.moveTo(gx0.sx, p.sy);
          ctx.lineTo(gx1.sx, p.sy);
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }

      // Crisp golden border around current active tile
      ctx.strokeStyle = '#f0b849';
      ctx.lineWidth = 2.4;
      ctx.strokeRect(tl.sx, tl.sy, rw, rh);
      ctx.restore();
    }

    _drawRoiOverlay(ctx) {
      const tl = this.imgNormToScreen(this.roi.x, this.roi.y);
      const br = this.imgNormToScreen(this.roi.x + this.roi.w, this.roi.y + this.roi.h);
      const imgTL = this.imgNormToScreen(0, 0);
      const imgBR = this.imgNormToScreen(1, 1);
      const rw = br.sx - tl.sx;
      const rh = br.sy - tl.sy;

      ctx.save();
      // Dim outside ROI within image bounds
      ctx.fillStyle = 'rgba(0, 0, 0, 0.52)';
      ctx.beginPath();
      ctx.rect(imgTL.sx, imgTL.sy, imgBR.sx - imgTL.sx, imgBR.sy - imgTL.sy);
      ctx.rect(tl.sx, tl.sy, rw, rh);
      ctx.fill('evenodd');

      // ROI border
      ctx.strokeStyle = '#e5a93b';
      ctx.lineWidth = 2;
      ctx.setLineDash(this.tool === 'roi' ? [] : [6, 4]);
      ctx.strokeRect(tl.sx, tl.sy, rw, rh);
      ctx.setLineDash([]);

      // Corner handles when ROI tool is active
      if (this.tool === 'roi') {
        const corners = [
          [tl.sx, tl.sy],
          [br.sx, tl.sy],
          [tl.sx, br.sy],
          [br.sx, br.sy]
        ];
        ctx.fillStyle = '#e5a93b';
        ctx.strokeStyle = '#16140e';
        ctx.lineWidth = 2;
        for (const [cx, cy] of corners) {
          ctx.beginPath();
          ctx.arc(cx, cy, 8, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    /**
     * Render full-resolution annotated result image (with count summary stamp) as Blob.
     */
    async exportAnnotatedImage(summaryInfo) {
      if (!this.image) return null;
      const maxEdge = 2048;
      const scale = Math.min(1, maxEdge / Math.max(this.imgW, this.imgH));
      const w = Math.round(this.imgW * scale);
      const h = Math.round(this.imgH * scale);

      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      ctx.drawImage(this.image, 0, 0, w, h);

      // ROI outline if set
      if (this.roi) {
        ctx.save();
        ctx.strokeStyle = 'rgba(229, 169, 59, 0.85)';
        ctx.lineWidth = Math.max(2, Math.round(w * 0.0025));
        ctx.setLineDash([10, 6]);
        ctx.strokeRect(this.roi.x * w, this.roi.y * h, this.roi.w * w, this.roi.h * h);
        ctx.restore();
      }

      // Draw crisp markers scaled proportionally to output resolution
      const theme = MARKER_THEMES[this.themeKey] || MARKER_THEMES.emerald;
      const diag = Math.hypot(w, h);
      const r = Math.max(7, Math.min(26, diag * this.medianRadiusNorm * 0.56 * this.markerScale));
      const fontSize = Math.max(9, Math.round(r * (this.points.length >= 100 ? 0.92 : 1.05)));

      ctx.save();
      ctx.font = `700 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      for (let i = 0; i < this.points.length; i++) {
        const p = this.points[i];
        const px = p.x * w;
        const py = p.y * h;
        const isManual = p.source === 'manual';

        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fillStyle = isManual ? theme.manualFill : theme.fill;
        ctx.fill();
        ctx.lineWidth = Math.max(1.5, r * 0.16);
        ctx.strokeStyle = isManual ? '#ffffff' : theme.ring;
        ctx.stroke();

        if (this.showNumbers) {
          ctx.fillStyle = isManual ? '#14120c' : theme.text;
          ctx.fillText(String(i + 1), px, py + 0.5);
        }
      }
      ctx.restore();

      // Draw clean bottom-right laboratory stamp badge
      const pad = Math.round(w * 0.02);
      const badgeFont = Math.max(16, Math.round(w * 0.022));
      const subFont = Math.max(12, Math.round(badgeFont * 0.62));
      const titleText = `烘干小麦计数：${this.points.length} 粒`;
      const parts = [];
      if (summaryInfo && summaryInfo.note) parts.push(summaryInfo.note);
      if (summaryInfo && summaryInfo.tgw) parts.push(`千粒重 ${summaryInfo.tgw}g`);
      const now = new Date();
      parts.push(
        `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')} ` +
        `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`
      );
      const subText = parts.join(' · ');

      ctx.save();
      ctx.font = `700 ${badgeFont}px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif`;
      const w1 = ctx.measureText(titleText).width;
      ctx.font = `500 ${subFont}px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif`;
      const w2 = ctx.measureText(subText).width;

      const boxW = Math.max(w1, w2) + pad * 2;
      const boxH = badgeFont + subFont + pad * 1.9;
      const bx = w - boxW - pad;
      const by = h - boxH - pad;

      ctx.fillStyle = 'rgba(18, 20, 18, 0.84)';
      ctx.strokeStyle = 'rgba(229, 169, 59, 0.65)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(bx, by, boxW, boxH, 12);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#e5a93b';
      ctx.font = `700 ${badgeFont}px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif`;
      ctx.textBaseline = 'top';
      ctx.fillText(titleText, bx + pad, by + pad * 0.65);

      ctx.fillStyle = '#e2ddd1';
      ctx.font = `500 ${subFont}px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif`;
      ctx.fillText(subText, bx + pad, by + pad * 0.65 + badgeFont + 6);
      ctx.restore();

      return new Promise((resolve) => c.toBlob(resolve, 'image/jpeg', 0.92));
    }
  }

  global.CountingStage = CountingStage;
  global.MARKER_THEMES = MARKER_THEMES;
})(window);
