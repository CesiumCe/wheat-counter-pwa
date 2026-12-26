/**
 * Camera Capture Module (getUserMedia rear camera + flashlight + 3x3 grid + file fallback)
 */
(function (global) {
  'use strict';

  class WheatCamera {
    constructor(elements, onCapture, onFallback) {
      this.modal = elements.modal;
      this.video = elements.video;
      this.grid = elements.grid;
      this.btnTorch = elements.btnTorch;
      this.btnGrid = elements.btnGrid;
      this.btnShutter = elements.btnShutter;
      this.btnClose = elements.btnClose;
      this.btnFallback = elements.btnFallback;

      this.onCapture = onCapture;
      this.onFallback = onFallback;

      this.stream = null;
      this.track = null;
      this.torchOn = false;
      this.gridOn = true;

      this._bind();
    }

    _bind() {
      this.btnClose.addEventListener('click', () => this.close());
      this.btnShutter.addEventListener('click', () => this.captureFrame());
      this.btnGrid.addEventListener('click', () => {
        this.gridOn = !this.gridOn;
        this.grid.classList.toggle('visible', this.gridOn);
        this.btnGrid.classList.toggle('active', this.gridOn);
      });
      this.btnTorch.addEventListener('click', () => this.toggleTorch());
      this.btnFallback.addEventListener('click', () => {
        this.close();
        if (this.onFallback) this.onFallback();
      });
    }

    async open() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        if (this.onFallback) this.onFallback();
        return;
      }

      try {
        this.stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1920 },
            height: { ideal: 1440 }
          },
          audio: false
        });
        this.video.srcObject = this.stream;
        await this.video.play();

        this.track = this.stream.getVideoTracks()[0] || null;
        this.torchOn = false;
        this._checkTorchSupport();

        this.grid.classList.toggle('visible', this.gridOn);
        this.btnGrid.classList.toggle('active', this.gridOn);
        this.modal.classList.add('open');
      } catch (err) {
        console.warn('Camera stream unavailable, falling back to native capture input:', err);
        this.close();
        if (this.onFallback) this.onFallback();
      }
    }

    _checkTorchSupport() {
      let supported = false;
      if (this.track && typeof this.track.getCapabilities === 'function') {
        const caps = this.track.getCapabilities();
        supported = Boolean(caps && caps.torch);
      }
      this.btnTorch.style.display = supported ? 'inline-flex' : 'none';
      this.btnTorch.classList.remove('active');
    }

    async toggleTorch() {
      if (!this.track) return;
      try {
        this.torchOn = !this.torchOn;
        await this.track.applyConstraints({ advanced: [{ torch: this.torchOn }] });
        this.btnTorch.classList.toggle('active', this.torchOn);
      } catch (err) {
        this.torchOn = false;
        this.btnTorch.classList.remove('active');
      }
    }

    captureFrame() {
      if (!this.video || !this.video.videoWidth) return;
      const c = document.createElement('canvas');
      c.width = this.video.videoWidth;
      c.height = this.video.videoHeight;
      const ctx = c.getContext('2d');
      ctx.drawImage(this.video, 0, 0, c.width, c.height);
      const dataUrl = c.toDataURL('image/jpeg', 0.94);
      this.close();
      if (this.onCapture) this.onCapture(dataUrl);
    }

    close() {
      this.modal.classList.remove('open');
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      this.track = null;
      this.video.srcObject = null;
      this.torchOn = false;
    }
  }

  global.WheatCamera = WheatCamera;
})(window);
