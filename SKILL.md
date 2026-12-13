---
name: video-rea-studio
description: End-to-end open-source video reverse-engineering, 30 fps Remotion production kit, and objective QA workbench (v2.1). Covers single-video & account-level deconstruction with Dual-Output separation (`human/` visual atlases + `agent/` engineering blueprints), native-FPS cyan-ruler `evidence-pack`, `motion-profile`, generic 30 fps `studio_kit/` v2 (9 primitives H-34..H-43 + decoupled 3-mode `SpeakerStageSlot`), `qa-check v2` (BC-58 shimmer guard & B3/B4/B5 audio gate), and `release-pack` with CC-BY attribution export.
---

# rea-video-max / Video-REA-Studio v2.1.1（逆向拆解 + 30 fps 通用生产底座 + 客观 QA 工作台）

> 核心理念：**一个引擎、三段飞轮（拆解取证 → 30 fps 通用生产 → 客观门禁发布）、人机严格分离**——给创作者看的部分极简图谱化（`human/`，不堆文字墙、不塞逐字稿），给生产 Agent 看的部分结构化且完全机读（`agent/`，覆盖包装、素材 BOM、动向转场节奏与叙事结构），全链路严格隔离 **`〔工具测量〕`** 与 **`〔Agent 判断〕`**。

---

## 0. 环境安装与依赖自检（Agent 首次接手必读）

```bash
# 1. 安装核心包与测试依赖（装完即可直接运行 evidence-pack / motion-profile / qa-check / release-pack）
pip install -e ".[dev]"

# 2. 若需运行完整整片拆解（analyze / account --analyze-samples），安装外部开源引擎 rea-video：
pip install "git+https://github.com/JuneYaooo/rea-video.git"
# 或指向本机已安装的 rea-video 可执行文件：
# export REA_VIDEO_BIN=/path/to/rea-video   (PowerShell: $env:REA_VIDEO_BIN="...")

# 3. 若需抓取抖音/B 站在线链接或账号主页，安装浏览器与下载扩展：
pip install -e ".[browser]"

# 4. 运行自检，查看 capabilities.full_analyze 是否为 true（缺失时会明确提示安装命令）：
rea-studio doctor
```

---

## 1. 快速命令（三段飞轮）

```bash
# 0. 环境自检与平台登录态（Cookie 存于仓外 ~/.cache/video-rea-studio/）
rea-studio doctor
rea-studio login douyin

# --- Stage 1: 逆向拆解与像素取证 ---
# 1. 单条视频全流程拆解（产出基础包 + v2 human/ 与 agent/ 双输出）
rea-studio analyze "<video_path_or_url>" -o "<out_dir>" --v2

# 1b. 在已有拆解目录上非破坏性升级为 v2 双输出（保留源目录只读）
rea-studio v2-build "<existing_run_dir>" -o "<new_v2_out_dir>" --title "<视频标题>"

# 2. Agent 看图填完 agent/review_contract.json 后统一回写（同步刷新 agent/ 与 human/）
rea-studio v2-apply-review "<v2_out_dir>"

# 3. 账号级 DNA 拆解（Layer A 全量快扫 -> Layer B 聪明抽样 -> Layer C 跨片 DNA）
rea-studio account "<douyin_or_bili_url_or_local_dir>" -o "<account_out_dir>" --max-videos 50
# 4GB 显存环境自动串行精拆未分析样本：
rea-studio account "<source>" -o "<account_out_dir>" --analyze-samples --stems fast

# 4. 镜头工艺、运动形态与原生帧率青色标尺取证条
rea-studio craft-scan "<video.mp4>" --shots "<breakdown_or_timeline.json>" -o "<craft_out_dir>"
rea-studio motion-profile "<video.mp4>" -o "<motion_out_dir>"
rea-studio evidence-pack "<video.mp4>" -o "<evidence_out_dir>"

# 5. 双输出契约校验 & 与基线量化对比
rea-studio validate "<out_dir>"
rea-studio compare "<v2_out_dir>" "<rea_dir>"

# --- Stage 3: 客观 QA 门禁与无损发布 ---
# 6. qa-check v2（音画同步 / EBU R128 / BC-58 背景抖动守卫 / 原生帧率黑帧扫 / 可选 B3-B4 音审 / 640x360 缩图板）
rea-studio qa-check "<video.mp4>" --timeline "<timeline.json>" --sfx-dir studio_kit/audio/sfx_clean -o "<qa_out_dir>" --boards --strict

# 6b. 独立通用音频门禁（B3 BGM 斜坡跳变 / B4 白噪音效 / 结尾纯人声）
rea-studio audio-gate --video "<video.mp4>" --timeline "<timeline.json>" --sfx-dir studio_kit/audio/sfx_clean --strict

# 7. 无损发布打包（成片、四端封面、单源口播稿、B站<=18字章节表、自动导出 CC-BY attributions.txt）
rea-studio release-pack "<video.mp4>" --timeline "<timeline.json>" --covers "<covers_dir>" --asset-manifest "<manifest.json>" -o "<release_dir>"
```

---

## 2. 给创作者看的交付映射与双输出目录契约（Stage 1 · 人机严格分离）

### 向创作者汇报的 4 项人话交付（不向用户堆砌内部工程编号）
当用户说「用 Video-REA-Studio 拆解一下这个视频」时，Agent 应综合 `human/`、`agent/` 与 `evidence-pack` 产出，向用户整理为以下 4 块可读结果（明确标注 `〔工具测量〕` 与 `〔Agent 判断〕`）：
- **节奏表**：来自 `agent/03_structure_hook_twist_ending.md` + `agent/02_performance_motion_rhythm.md` + `human/rhythm_atlas.png`（分段起止、切镜与素材/关键词时机）；
- **音频表**：来自 `agent/02_performance_motion_rhythm.md`（语速、停顿、BGM 进出与能量变化）；
- **音效表**：来自 `agent/01_assets_and_provenance.md`（SFX 模板时刻）+ `agent/02_performance_motion_rhythm.md`（对应画面动作）；
- **风格总结**：来自 `agent/00_packaging_cover_title_desc.md`、`agent/01_assets_and_provenance.md` 与 `evidence-pack` 逐帧抽检（构图、配色、排版、叙事与惯用手法）。

### 单视频输出（`<v2_out_dir>/`）
- **`human/`（给人看 · 白名单仅限 3 文件，严禁逐字稿与长表）**
  - `human/atlas.html` — 零 CDN 交互式单视频可视化图谱（结构骨架流 + 悬停同步多轨曲线 + 模板环图 + 声画超额对齐图 + 开头/高光/反转/结尾卡片）
  - `human/overview_atlas.png` — 一图流总览高清图谱
  - `human/rhythm_atlas.png` — 10 轨共轴高精节奏图谱（光流/动效强度、F0 语调、音频能量、节拍与高光/再钩点）
- **`agent/`（给 Agent 看 · 渐进披露工程蓝图）**
  - `agent/INDEX.md` — 入口地图（含 token 预算与复核状态）
  - `agent/00_packaging_cover_title_desc.md` + `packaging_meta.json` + `cover.jpg` — 维度 0：封面视觉/色板/首帧差异 + 标题公式 + 简介与话题标签
  - `agent/01_assets_and_provenance.md` + `assets_manifest.json` + `unique_assets_sheet.jpg` — 维度 1：素材 BOM + 来源版权状态 + `bg_signature` 模板聚类 `T1..Tk` + pHash 去重元素 + SFX 模板
  - `agent/02_performance_motion_rhythm.md` + `performance_timeline.json` — 维度 2：15 fps 镜内动向 + 精确转场边界分 + 12 fps 长片文字入出场追踪 + 9 组循环移位置换声画关联（附随机基线与超额百分比）+ 10 轨节奏
  - `agent/03_structure_hook_twist_ending.md` + `structure_blueprint.json` — 维度 3：开头三轨钩子 + 多模态高光峰值 + 中段反转/再钩点候选 + 结尾/CTA 分析 + `timeline_context` + 写作/TTS 量化约束
  - `agent/shots/shot_XXX.json` — 按需读取的逐镜帧级工程卡
  - `agent/review_contract.json` — 多模态看图复核契约（强制引用 `evidence_ids`）

### 拆账号输出（`<account_out_dir>/`）
- **`human/`（白名单仅限 2 文件）**：`human/account_atlas.html`、`human/account_dna.png`
- **`agent/`**：`ACCOUNT_INDEX.md`、`account_catalog.json`、`sampling_plan.json`、`account_dna.json`（每条 DNA 强制带 `support_n/eligible_n` 分母与 `counterexamples` 反例）、`01_account_positioning_and_hits.md`、`02_reusable_style_and_assets_dna.md`、`03_viral_structure_and_playbook.md`、`04_cover_and_ctr_dna.md` + `cover_manifest.json` + `title_desc_analysis.json` + `cover_wall_sheet.jpg`

---

## 3. Stage 2 · 通用 30 fps 生产底座（`studio_kit/` v2）

生产前先读 [studio_kit/README.md](studio_kit/README.md) 与通用机读门禁 [channel_gate_defaults.v2.json](studio_kit/specs/channel_gate_defaults.v2.json)：

| 能力模块 | 路径 / 组件 | 关键约束 |
| :--- | :--- | :--- |
| **独立 30 fps 脚手架** | `studio_kit/remotion_template/` | 默认 **30 fps**，所有动效经 `useVideoConfig().fps` 换算；底部预留 `>= 116 px` 字幕安全区；严禁导入 `_deprecated_v1/` |
| **9 套光学/运动原语** | `studio_kit/remotion/primitives/`（`H-34..H-43`） | `DualClipHighlightText`、`OpticalPaperZoom`、`MonotonicAnchorCamera`（0 折返）、`PincushionScanlineShell`、`OpticalBloomCard`、`InPlaceCounterReveal`、`PitchBlackSplitCard`、`OpposingConvergenceRail`、`CharVerticalRiseLine` |
| **三模式解耦口播位** | `studio_kit/remotion/EditorialCanvas.tsx` → `SpeakerStageSlot` | `video`（实拍口播/桌面双手）/ `prop_centerpiece`（3–5s 暗桌实物中轴）/ `desk_ambient`（≤2.5–3.0s 纯暗桌空镜），前景叠层零改动复用，严禁虚线文字占位卡 |
| **2×/4× 网页净图采集** | `studio_kit/capture/capture_web.mjs` | 无头 CDP 截 2×/4× Retina 净图并同步导出 DOM `Range` 词边界 JSON（`--phrases` + `--out-layout`），禁止手填荧光笔坐标；`NativeWebSticker.tsx` 默认 `multiply` `#FCF902` |
| **离线光学预畸变** | `studio_kit/assets/prewarp_lens.py` | Python float32 Catmull-Rom 双三次重映射离线烘焙枕形畸变与桶形位移图，渲染期零逐帧畸变开销 |
| **词级时间轴与稀疏混音** | `studio_kit/audio/build_timeline.py` & `build_master_audio.py` | 单源字幕 `<= 16` 字；BGM 稀疏覆盖 33–37%、连续斜坡人声压低 13–20 dB + `1500Hz -6dB` EQ、干音效 `sfx_clean/`、结尾纯人声抽干 |
| **分镜哈希缓存渲染** | `studio_kit/render/render_cached.mjs` | 按镜头 SHA-256 内容哈希缓存片段，支持 `--proxy` 720p 快速草稿与 `heavyOptics` 单并发保护，改动局部镜头时避免整片重渲 |
| **资产原像素与署名校验** | `studio_kit/assets/validate_manifest.py` | 校验真实磁盘像素 vs `native_source_px`、拦截 B11 假放大（允许 `b11_exempt_bokeh` 显式豁免）、导出 CC-BY `attributions.txt` |

---

## 4. 工程红线与对抗评审纪律（R1–R7）

1. **汇报规范**：所有汇报遵守 [AGENTS.md](AGENTS.md)（结论前置、简洁明确、图表优先）；制作 Agent 仅报告改动与客观测量结果，不使用绝对化或越权放行措辞。
2. **来源隔离与像素取证（R4）**：`〔工具测量〕` 同步/关联指标必须附随机或循环移位基线；凡描述参考原片视觉现象，必须附 `evidence-pack` 帧号与像素读数；未验证版权一律标 `unknown`。
3. **禁止刷分与旧组件污染（BC-58）**：静止率在 `qa-check v2` 中仅为诊断观测项，严禁叠每帧漂移噪点刷低静止率（硬门禁 `bg_shimmer_mad_median <= 1.5`）；严禁导入 `studio_kit/remotion/_deprecated_v1/`。
4. **动效与边界守卫（R1/R2/R3/R5）**：入场镜必查 `0..15f` 标尺条；纯缩放镜四边折返须为 `0/0/0/0`；铺底/遮罩层全时 `scale >= 1.0`；逐字动画末字须在镜尾前 `>= 3f` 达 `opacity >= 0.80`。
5. **只读基线与开源洁净**：历史基线目录只读保留，新验证写入独立目录；私有频道配置（`channel_profile.json`）、本地克隆音色、第三方原片 `runs/`、`etudes/` 与登录 Cookie 严禁提交公开仓库。
