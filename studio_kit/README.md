# Video-REA-Studio 可复用生产母版套件（`studio_kit/` · v2.1）

> 面向开源复用的通用、去品牌硬编码生产底座。默认帧率 **30 fps**，所有组件动态读取 `useVideoConfig().fps`，内置底部 **116 px 字幕安全区**、**三模式解耦口播位**（支持真人口播/双手实拍与无口播实物/空镜无缝切换）、**9 套光学与物理运动学原语**、**离线 float32 镜头预畸变**、**分镜哈希缓存渲染器**、**BC-58 背景抖动守卫**与 **CC-BY 自动署名导出**。创作者可将个人频道常量保存在仓外私有 `profile.json`，避免与公开开源仓库耦合。

## 一、目录结构与资产映射

| 目录 / 文件 | 资产类型 | 解决什么问题 / 怎么用 |
| :--- | :--- | :--- |
| `specs/channel_gate_defaults.v2.json` | 通用机读工程门禁（SSOT） | 统一 30 fps 默认、B7 字号（≥26/20px）、116px 字幕安全区、B5 响度（`-14 LUFS / -1.5 dBTP`）、BC-58 守卫与 R1–R7 门禁 |
| `specs/style_card.example.json` | 单期风格卡模板 | 每期按题材自由切换 2–3 种视觉空间、H-31 字体分工与口播位模式，不锁死单一配色 |
| `remotion/DesignTokens.ts` | 通用 Design Tokens（v2） | `STUDIO_COLORS`（含 `#FCF902` / `#CAC802` 真柠檬黄荧光笔）、`STUDIO_FONTS`（H-31 分工）、`STUDIO_LAYOUT`（`30 fps`、`116px` 安全区） |
| `remotion/EditorialCanvas.tsx` | 通用舞台与解耦口播位 | `LightEditorialBg`（零动态噪点、零 900f 蠕动）、`SpeakerStageSlot`（`video` / `prop_centerpiece` / `desk_ambient` 三模式解耦）、`SubtitlePill`、`PushSlideTransition`（动态 `fps`） |
| `remotion/NativeWebSticker.tsx` | 一手原帖推近贴纸组件 | 真网页 2×/4× 截屏 + 推近到原句行 + `multiply` `#FCF902` 柠檬黄高亮 + 忠实原句中文贴纸（无边框模式、≥20px 字号底线） |
| `remotion/primitives/` | **9 套参数化光学/运动学原语（`H-34..H-43`）** | `MonotonicAnchorCamera`、`PincushionScanlineShell`、`OpticalBloomCard`、`DualClipHighlightText`、`InPlaceCounterReveal`、`PitchBlackSplitCard`、`OpposingConvergenceRail`、`CharVerticalRiseLine`、`OpticalPaperZoom`（全部动态 `fps` + `116px` 字幕安全区 + R2/R5 保护） |
| `remotion_template/` | 独立 Remotion 4.x 脚手架 | 自带 `package.json` / `tsconfig.json` / 30 fps 入口，脱离外部工作区 `node_modules` 耦合 |
| `capture/capture_web.mjs` | 2×/4× 网页净图与 DOM 词坐标采集器 | 无头 Edge/Chromium CDP 截 16:9 2×/4× 浅色净图、自动开 `<details>`、动态端口防冲突，并导出 DOM `Range` 词边界 JSON |
| `assets/prewarp_lens.py` | 离线 float32 光学镜头预畸变工具 | 纯 NumPy Catmull-Rom 双三次重映射离线预烘焙枕形畸变与桶形位移图，渲染期零逐帧畸变开销 |
| `assets/validate_manifest.py` | 资产库原生像素与署名校验器 | 核对磁盘真实像素 vs `native_source_px`、拦截假放大与 B11 超标（支持 `b11_exempt_bokeh` 豁免）、自动导出 `attributions.txt` |
| `audio/build_timeline.py` | 30 fps 词级时间轴与字幕生成器 | 输入 `script_meta.json` + 配音 WAV 目录 → 呼吸停顿、≤16 字字幕、可选 `--word-align`（JSON / `faster-whisper`）词级时间戳 |
| `audio/build_master_audio.py` | 2-pass 稀疏 BGM 广播级混音引擎 | 2-pass 线性 `loudnorm`（`-14.0 LUFS / -1.7 dBTP`）+ `coverage_mode: "sparse"`（33–37% 覆盖、13–20 dB 斜坡让位）+ `1500Hz -6dB` EQ + 结尾抽干 |
| `audio/sfx_clean/` | 洁净低中频干音效池 | `wood_tap / key_tap / mac_click / marker_swipe / soft_sub` + `sfx_catalog.json` 频谱表 |
| `render/render_cached.mjs` | 分镜内容哈希增量缓存渲染器 | 按镜头 SHA-256 哈希缓存分段 MP4（命中段 `0.0s` 复用）、`heavyOptics` 自动单并发、支持 `--proxy` 720p 草稿与 FFmpeg 无损合流混音 |

---

## 二、快速上手命令

### 1. 初始化独立 Remotion 工程（30 fps 默认）
```powershell
cd studio_kit/remotion_template
npm install
npm run typecheck
npm run dev
```

### 2. 2×/4× 真网页净图 + DOM 词边界坐标采集
```powershell
node studio_kit/capture/capture_web.mjs --url "https://example.com/article" --out "out/page_4x.png" --scale 4 --color-scheme light --open-details all --phrases "target phrase" --out-layout "out/page_layout.json"
```

### 3. 离线 float32 枕形预畸变 & 资产原像素校验
```powershell
.\.venv\Scripts\python.exe studio_kit/assets/prewarp_lens.py pincushion out/page_4x.png out/page_warped.png --k 0.28
.\.venv\Scripts\python.exe studio_kit/assets/validate_manifest.py path/to/manifest.json --out-attributions out/attributions.txt
```

### 4. 分镜哈希缓存渲染（改单镜免全片重渲）
```powershell
node studio_kit/render/render_cached.mjs --entry studio_kit/remotion_template/src/index.ts --comp EpisodeStarter --shots shots.json --cache-dir out/cache --out out/episode.mp4
```

### 5. 客观 QA 门禁 + 独立音审 + 无损发布打包
```powershell
rea-studio qa-check out/episode.mp4 --timeline timeline.json --sfx-dir studio_kit/audio/sfx_clean -o out/qa --boards --strict
rea-studio audio-gate --video out/episode.mp4 --timeline timeline.json --sfx-dir studio_kit/audio/sfx_clean --strict
rea-studio release-pack out/episode.mp4 --timeline timeline.json --covers out/covers --asset-manifest path/to/manifest.json -o release_final
```

---

## 三、新片开机 6 条硬红线

1. **绝不用动态噪点刷静止率（BC-58）**：颗粒须为静止质感；`qa-check v2` 已将静止率降为诊断观测项，并对平底区帧间抖动执行 `bg_shimmer_mad_median <= 1.5` 硬门禁。
2. **绝不用虚线占位卡与简笔画假道具（BC-54 / BC-56）**：口播位统一用 `SpeakerStageSlot`（能实拍用 `video`，无口播按题材切 `prop_centerpiece` / `desk_ambient`）；实物用真照片或去白边无字实物抠图。
3. **绝不做假汉化白卡与偏橙荧光色（BC-32 / BC-57 / BC-61）**：真网页 2×/4× 截屏 + `multiply` `#FCF902` 荧光高亮 + 原句贴纸；不写「一手原帖汉化」。
4. **绝不撞底部 116px 字幕带与字号底线（B7 / B9）**：1080p 信息字 ≥26px、次级标注 ≥20px；所有前景大字与实物落位避开底部 116px 字幕胶囊区。
5. **绝不做逆风折返与未完结尾帧（R2 / R5 / BC-65 / BC-71）**：纯缩放用固定单锚点解析单调曲线；铺底图层全时 `scale >= 1.0`；逐字动画末字须在镜尾前 ≥3 帧达 `opacity >= 0.80`。
6. **绝不覆盖历史基线与定稿**：新实验、新版本、发布包一律写入独立新目录；公开仓库绝不提交 `runs/` 下的第三方版权原片、Cookie 或私人频道隐私配置。
