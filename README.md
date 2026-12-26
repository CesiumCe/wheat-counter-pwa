# 麦粒点数 — 烘干小麦拍照计数 PWA

一款轻量、**纯本地离线运行**的烘干小麦拍照计数 PWA（Progressive Web App），零后端、零外部依赖，直接推送到 **GitHub Pages** 即可在 iOS / Android / Windows / macOS 全平台浏览器或主屏幕桌面安装使用。

## 核心功能

- **烘干小麦专用识别引擎（纯前端离线）**：
  - 针对烘干小麦的金黄/浅褐暖色特征与白纸/深底阴影做色彩-亮度联合抑制，过滤灰影与细碎麦壳。
  - 自动光照场展平，适应室内灯光与手机边缘暗角。
  - 基于精确二维欧氏距离变换（EDT）与谷值检测，智能拆分紧邻粘连的麦粒。
- **高效人工修正（保留完整复核流程）**：
  - **智能 ± 模式**：点空白麦粒 `+1`（以高亮反色圆环区分人工新增），点已有标记 `-1`。
  - **仅添加模式**：防误删邻近标记，适合密集粘连区域补点。
  - **滑动橡皮擦**：单指涂抹或点按，快速批量擦除误检。
  - **双指缩放 / 滚轮缩放 & 平移浏览**、**按住看原图对比**、**框选计数区域（ROI）**、**最多 80 步撤销 / 重做**（支持 `Ctrl+Z` / `Ctrl+Y` / `1~5` 快捷键）。
- **农业/粮库实用扩展**：
  - 实时 **千粒重（TGW）** 换算（输入称重克数自动计算 `重量 ÷ 粒数 × 1000`）。
  - 离线 **IndexedDB 历史批次存档**（可随时重开历史照片继续人工修正），支持一键导出 UTF-8 CSV 表格。
  - 一键导出 **带编号标记与计数印章的高清结果图**。
  - **双引擎离线识别 + 逐块复核**：支持「⚡ 极速分块算法」（零下载、毫秒级）与「🧠 AI 深度模型」（浏览器端 `onnxruntime-web` WASM 离线运行量化 `YOLO26s` 麦粒检测模型 + SAHI 切块推理，自动过滤麦壳与石子杂质）。

## AI 模型致谢

- 内置轻量量化检测模型 `models/wheat-yolo26s-q8.onnx`（10.3 MB）转换自开源权重 [`berkimren/hrw-wheat-grading-yolo26s-seg-640-v1`](https://huggingface.co/berkimren/hrw-wheat-grading-yolo26s-seg-640-v1)（AGPL-3.0；训练集基于 CC BY 4.0 数据集 DOI `10.5281/zenodo.22905434`）。

## 推送到 GitHub 并启用全平台 PWA

```bash
git init -b main
git add .
git commit -m "feat: initial wheat counter PWA"
git remote add origin https://github.com/<你的用户名>/<你的仓库名>.git
git push -u origin main
```

1. 打开 GitHub 仓库 → **Settings** → **Pages**。
2. 在 **Build and deployment** → **Source** 选择 **GitHub Actions**（仓库已内置 `.github/workflows/pages.yml`），或直接选择 **Deploy from a branch (`main` / `/root`)**。
3. 等待约 30 秒生成 `https://<你的用户名>.github.io/<你的仓库名>/`（HTTPS 环境下即可正常调用摄像头与 PWA 离线安装）：
   - **iOS Safari**：点底部「分享」→「添加到主屏幕」。
   - **Android Chrome / Edge**：点页面顶部安装提示或菜单「安装应用」。
   - **桌面 Chrome / Edge**：点击地址栏右侧安装图标。
