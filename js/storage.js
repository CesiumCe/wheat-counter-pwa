/**
 * Offline IndexedDB storage for wheat counting history & batch records.
 */
(function (global) {
  'use strict';

  const DB_NAME = 'wheat_counter_pwa_db';
  const DB_VERSION = 1;
  const STORE_RECORDS = 'records';

  function openDB() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = (e) => {
        const db = e.target.result;
        if (!db.objectStoreNames.contains(STORE_RECORDS)) {
          const store = db.createObjectStore(STORE_RECORDS, { keyPath: 'id' });
          store.createIndex('updatedAt', 'updatedAt', { unique: false });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function saveRecord(record) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_RECORDS, 'readwrite');
      const store = tx.objectStore(STORE_RECORDS);
      const now = Date.now();
      const payload = Object.assign(
        {
          id: record.id || ('rec_' + now + '_' + Math.random().toString(36).slice(2, 7)),
          createdAt: record.createdAt || now,
          updatedAt: now
        },
        record,
        { updatedAt: now }
      );
      const req = store.put(payload);
      req.onsuccess = () => resolve(payload);
      req.onerror = () => reject(req.error);
    });
  }

  async function listRecords() {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_RECORDS, 'readonly');
      const store = tx.objectStore(STORE_RECORDS);
      const idx = store.index('updatedAt');
      const req = idx.openCursor(null, 'prev');
      const items = [];
      req.onsuccess = (e) => {
        const cursor = e.target.result;
        if (cursor) {
          items.push(cursor.value);
          cursor.continue();
        } else {
          resolve(items);
        }
      };
      req.onerror = () => reject(req.error);
    });
  }

  async function getRecord(id) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_RECORDS, 'readonly');
      const req = tx.objectStore(STORE_RECORDS).get(id);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  }

  async function deleteRecord(id) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_RECORDS, 'readwrite');
      const req = tx.objectStore(STORE_RECORDS).delete(id);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  }

  async function clearAllRecords() {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_RECORDS, 'readwrite');
      const req = tx.objectStore(STORE_RECORDS).clear();
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  }

  /**
   * Generate a compact JPEG thumbnail + reasonable storage-size image from an HTMLImageElement / Canvas.
   */
  function compressImageForStorage(sourceImg, maxDim, quality) {
    const sw = sourceImg.naturalWidth || sourceImg.width;
    const sh = sourceImg.naturalHeight || sourceImg.height;
    const scale = Math.min(1, maxDim / Math.max(sw, sh));
    const w = Math.max(1, Math.round(sw * scale));
    const h = Math.max(1, Math.round(sh * scale));
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    ctx.drawImage(sourceImg, 0, 0, w, h);
    return c.toDataURL('image/jpeg', quality);
  }

  /**
   * Export records list to UTF-8 BOM CSV for direct opening in Excel / WPS.
   */
  function exportRecordsToCSV(records) {
    const header = ['记录时间', '批次备注', '总粒数', '自动识别', '人工新增', '人工删除', '样品重量(g)', '千粒重(g/1000粒)'];
    const escapeCell = (val) => {
      const str = String(val == null ? '' : val);
      if (/[",\n]/.test(str)) return '"' + str.replace(/"/g, '""') + '"';
      return str;
    };
    const rows = records.map((r) => {
      const dt = new Date(r.updatedAt || r.createdAt);
      const timeStr = dt.getFullYear() + '-' +
        String(dt.getMonth() + 1).padStart(2, '0') + '-' +
        String(dt.getDate()).padStart(2, '0') + ' ' +
        String(dt.getHours()).padStart(2, '0') + ':' +
        String(dt.getMinutes()).padStart(2, '0');
      const tgw = (r.weightGrams > 0 && r.totalCount > 0)
        ? ((r.weightGrams / r.totalCount) * 1000).toFixed(2)
        : '';
      return [
        timeStr,
        r.note || '烘干小麦批次',
        r.totalCount,
        r.autoInitialCount ?? r.autoCount ?? '',
        r.manualAdded ?? 0,
        r.manualRemoved ?? 0,
        r.weightGrams > 0 ? r.weightGrams : '',
        tgw
      ].map(escapeCell).join(',');
    });
    return '\uFEFF' + [header.join(','), ...rows].join('\n');
  }

  global.WheatStorage = {
    saveRecord,
    listRecords,
    getRecord,
    deleteRecord,
    clearAllRecords,
    compressImageForStorage,
    exportRecordsToCSV
  };
})(window);
