# Video-REA-Studio v2.1

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Remotion 4.x · 30 fps](https://img.shields.io/badge/Remotion-4.x%20%C2%B7%2030fps-0B84F3.svg)](studio_kit/README.md)

**面向知识科普与视频制作 Agent 的端到端开源飞轮：单视频/账号深度逆向拆解 → 通用 30 fps 光学与运动学生产底座（`studio_kit/`）→ 客观量化验片与合规发布打包。**

全链路坚持两项底层工程纪律：
- **来源严格隔离**：每项输出明确区分 **`〔工具测量〕`**（FFprobe / 光流 / 逐帧像素 / EBU R128 / 排列检验等客观读数）与 **`〔Agent 判断〕`**（结构归纳、修辞分析与视觉策划）；
- **人机严格分离**：逆向拆解输出分为给创作者十秒速览的极简可视化图谱（`human/`）与给生产 Agent 按需读取的结构化工程蓝图（`agent/`）。

---

## 一、v2.1 开源三段式飞轮架构

```mermaid
flowchart LR
  subgraph S1["Stage 1 · 逆向拆解与取证"]
    A1["analyze --v2 / account<br/>单视频人机双输出 + 账号跨片 DNA"]
    A2["craft-scan + motion-profile<br/>镜头工艺 G1-G8 + 光流/PPT 感诊断"]
    A3["evidence-pack<br/>原生帧率青色标尺 0..15f 入场与切点帧条"]
    A1 --> A2 --> A3
  end

  subgraph S2["Stage 2 · 通用 30 fps 生产底座 (studio_kit/)"]
    B1["视觉与采集<br/>capture_web.mjs (2x/4x + DOM Range)<br/>prewarp_lens.py (float32 离线预畸变)<br/>validate_manifest.py (B11 & CC-BY)"]
    B2["音频管线<br/>build_timeline.py (词级对齐 + <=16字字幕)<br/>build_master_audio.py (33-37% 稀疏 BGM + 干音效)"]
    B3["Remotion 30 fps 渲染<br/>9 套光学/运动原语 (H-34..H-43)<br/>SpeakerStageSlot 三模式解耦<br/>remotion_template/ + render_cached.mjs"]
    B1 --> B3
    B2 --> B3
  end

  subgraph S3["Stage 3 · 客观 QA 门禁与发布"]
    C1["qa-check v2<br/>BC-58 背景抖动守卫 + 通用 B3/B4/B5 音审<br/>原生帧率黑帧扫 + 640x360 手机缩图板"]
    C2["release-pack<br/>无损发布包 + 四端封面 + <=18字章节表<br/>+ 自动导出 CC-BY attributions.txt"]
    C1 --> C2
  end

  S1 -->|"参数化提炼 (85 分单镜止步)"| S2
  S2 -->|"成片 MP4 + timeline.json"| S3
  S3 -.->|"复盘反哺门禁与风格卡"| S1
```

---

## 二、三大阶段核心能力

### Stage 1 · 单视频深度逆向与账号级 DNA 拆解
| 模块 / 命令 | 解决什么问题 | 核心产出〔工具测量〕+〔Agent 判断〕 |
| :--- | :--- | :--- |
| `rea-studio analyze --v2` | 单条本地 `.mp4` 或平台链接全流程拆解 | 封面/标题/简介包装法医、素材 BOM 与去重模板 `T1..Tk`、15 fps 镜内动向与 12 fps 长片文字突发追踪、9 组循环移位置换声画关联检验（含随机基线与 z 分数）、10 轨共轴 `rhythm_atlas.png` 及零 CDN 交互式 `human/atlas.html` |
| `rea-studio account` | 抖音/B 站主页、本地目录或清单 JSON 跨片拆解 | Layer A 全量快扫与离群爆款打分 → Layer B 聪明抽样（爆款 + 中位基线 + 最新 + 多样性）→ Layer C 跨片 DNA 聚合（强制附 `support_n/eligible_n` 分母与反例 `counterexamples`） |
| `rea-studio craft-scan` | 视觉工艺与镜头运动法医扫描 | G1 镜内子拍入场节奏、G2 推拉平移速率、G3 无限画布多站轨道、G8 主体占屏比/出血与纹理活度 |
| `rea-studio motion-profile` | 诊断画面运动形态，区分真演进与幻灯片式切换 | 基于逐帧光流与变化面积分布，量化局部小块闪动与连续运镜/物体变形占比 |
| `rea-studio evidence-pack` | 消除二手转述幻觉与漏检入场动效 | 锁定源片原生帧率，输出带青色像素标尺的 `0..15f` 入场逐帧条与切点前后对照条，确保每条对标描述有精确帧号与像素依据 |

### Stage 2 · 通用 30 fps 生产底座（`studio_kit/`）
详细目录与组件说明见 [studio_kit/README.md](studio_kit/README.md)。默认锁定 **30 fps**，所有动效动态读取 `useVideoConfig().fps`、强制预留底部 **`>= 116 px` 字幕安全区**与 **B7 字号底线（1080p 信息字 `>= 26 px` / 次级标注 `>= 20 px`）**：

- **9 套参数化光学与运动学原语（`studio_kit/remotion/primitives/`，`H-34..H-43`）**：覆盖高亮扫过字翻黑（`DualClipHighlightText` / H-34）、倾斜纸页光学推近与色散（`OpticalPaperZoom` / H-12 & H-14）、固定单锚点解析单调缩放防逆风起笔（`MonotonicAnchorCamera` / H-37）、枕形离线预畸变 + 笔直 CRT 扫描线外壳（`PincushionScanlineShell` / H-38）、三层高光优先溢光闪入卡（`OpticalBloomCard` / H-39）、定宽原地整数叠化计数淡入（`InPlaceCounterReveal` / H-40）、纯黑硬边暗底分屏 + 粗白子句高亮（`PitchBlackSplitCard` / H-41）、无限画布上下反向合拢排版与打字光标（`OpposingConvergenceRail` / H-35 & H-42）以及逐字自下而上短距浮现（`CharVerticalRiseLine` / H-43）。
- **三模式解耦口播位（`SpeakerStageSlot`）**：将底层口播画面与前景信息叠层解耦，支持 `video`（真人口播 / 俯拍双手实拍）、`prop_centerpiece`（暗桌实物中轴，3–5s）与 `desk_ambient`（纯暗桌氛围短转折，≤2.5–3.0s）单属性无缝切换，替代违禁虚线文字占位卡。
- **高分网页净图与 DOM 词坐标采集（`studio_kit/capture/capture_web.mjs`）**：通过本机无头 Chromium/Edge CDP 输出 2×/4× Retina 净图，自动关闭弹窗并同步导出 DOM `Range.getBoundingClientRect()` 词边界 JSON，杜绝手填荧光笔坐标偏移。
- **离线 float32 光学镜头预畸变（`studio_kit/assets/prewarp_lens.py`）**：离线 Catmull-Rom 双三次重映射预烘焙枕形镜头畸变并可生成 Brown-Conrady 桶形位移图，渲染期零逐帧畸变开销。
- **词级对齐时间轴与稀疏 BGM 混音（`build_timeline.py` / `build_master_audio.py`）**：单源口播生成词级时间戳与 `<= 16` 字零断词字幕；支持 33–37% 稀疏 BGM 覆盖、13–20 dB 连续斜坡人声避让、`1500 Hz -6 dB` 人声让位 EQ、低中频干音效池（`sfx_clean/`）及结尾纯人声抽干。
- **独立 30 fps 脚手架与分镜哈希增量渲染**：`studio_kit/remotion_template/` 自带独立 `package.json` / `tsconfig.json`；配合 `studio_kit/render/render_cached.mjs` 按镜头内容 SHA-256 哈希缓存片段、支持 `--proxy` 720p 快速草稿与 `heavyOptics` 自动单并发保护，仅重渲改动镜头。
- **视觉资产原像素与版权校验（`validate_manifest.py`）**：实测磁盘像素对比 `native_source_px`，拦截 Lanczos 假放大与 B11 超限（`<= 1.5×`，支持极重焦外底图显式豁免 `b11_exempt_bokeh`），并自动汇出 CC-BY 署名条目。

### Stage 3 · 客观 QA 门禁与合规发布打包
- **`rea-studio qa-check`（v2）**：用同一把尺子测量对标参考片与自产成片——校验 VFR / 音画同步差（`<= 0.05 s`）、EBU R128 响度（`-15.5 ~ -13.0 LUFS`，True Peak `<= -1.5 dBFS`）、**BC-58 背景抖动守卫**（硬门禁 `bg_shimmer_mad_median <= 1.5`，静止率仅作诊断观测不作及格线，杜绝用动态噪点刷分）、原生帧率纯黑帧/半屏黑块扫描、通用 B3/B4/B5 音频门禁（0 处 BGM 跳变、0 处白噪音效、结尾纯人声检出）以及 `640×360` 逐句手机缩图板。
- **`rea-studio release-pack`**：以只读方式无损汇总终版 MP4、四端原生封面（16:9 / 4:3 / 3:4 / 9:16）、单源定稿口播稿、B 站 `<= 18` 字章节表，并可挂载 `--asset-manifest` 自动导出 `attributions.txt` 满足 CC-BY 署名合规。

---

## 三、快速安装

### 1. Python 引擎安装（推荐 Python 3.10+）

```bash
# 克隆仓库并安装核心与开发测试依赖
git clone https://github.com/yuzhang-ai/Video-REA-Studio.git
cd Video-REA-Studio
pip install -e ".[dev]"

# 可选：若需抓取在线平台链接与账号主页，安装浏览器/下载扩展
pip install -e ".[browser]"

# 环境自检（检查 ffmpeg/ffprobe、ASR 运行时、中文字体与缓存）
rea-studio doctor
```

### 2. 独立 30 fps Remotion 生产模板初始化

```bash
cd studio_kit/remotion_template
npm install
npm run typecheck
npm run dev
```

---

## 四、CLI 常用命令速查

| 阶段 | 命令 | 用途 |
| :--- | :--- | :--- |
| 环境与登录 | `rea-studio doctor` / `rea-studio login douyin` | 工具链自检；打开隔离浏览器缓存登录态（存于仓外 `~/.cache/video-rea-studio/`） |
| 单视频拆解 | `rea-studio analyze "<video_or_url>" -o runs/demo --v2` | 一键生成基础拆解与 v2 `human/` + `agent/` 双输出 |
| 非破坏升级 | `rea-studio v2-build runs/old_run -o runs/old_run_v2` | 保留旧目录只读，输出新版双输出包 |
| 回写复核 | `rea-studio v2-apply-review runs/demo` | Agent 填完 `agent/review_contract.json` 后同步刷新双输出 |
| 账号 DNA | `rea-studio account "<url_or_dir>" -o runs/acc_demo --max-videos 50` | 全量快扫 → 聪明抽样 → 跨片 DNA 与封面墙 |
| 工艺与运动 | `rea-studio craft-scan demo.mp4 --shots runs/demo/rea/breakdown.json -o out/craft` | G1–G8 镜内子拍、运镜与占屏比法医扫描 |
| 运动形态 | `rea-studio motion-profile demo.mp4 -o out/motion` | 诊断局部小块变化与连续运镜占比，辅助识别 PPT 感 |
| 标尺取证条 | `rea-studio evidence-pack demo.mp4 -o out/evidence` | 按原生帧率输出带青色标尺的入场 `0..15f` 与切点证据条 |
| 严格校验 | `rea-studio validate runs/demo` / `rea-studio compare runs/demo runs/demo/rea` | 校验双输出契约（防逐字稿泄露、防悬空 ID）并与基线对比 |
| 验片门禁 | `rea-studio qa-check out/final.mp4 --timeline timeline.json --sfx-dir studio_kit/audio/sfx_clean -o out/qa --boards --strict` | 音画差、响度、BC-58 抖动守卫、黑帧扫描、可选 B3/B4/结尾音审与手机缩图板 |
| 独立音审 | `rea-studio audio-gate --video out/final.mp4 --timeline timeline.json --sfx-dir studio_kit/audio/sfx_clean --strict` | 通用 B3（BGM 斜坡跳变）、B4（白噪嘶声音效频谱）与结尾纯人声门禁 |
| 发布打包 | `rea-studio release-pack out/final.mp4 --timeline timeline.json --covers covers/ --asset-manifest assets/manifest.json -o release_final` | 无损汇总成片、封面、口播稿、B 站章节表与 CC-BY `attributions.txt` |

---

## 五、开源底座与私人频道配置的解耦模式

本仓库只承载**品牌无关的通用引擎、默认工程门禁与参数化组件**；创作者的个人频道资产与商业数据严格放在仓外私有工作区，互不污染：

| 层级 | 存放位置 | 包含内容 | 是否提交公开仓库 |
| :--- | :--- | :--- | :---: |
| **通用工程门禁（SSOT）** | `studio_kit/specs/channel_gate_defaults.v2.json` | 30 fps 默认、116 px 字幕安全区、B5 响度、BC-58 抖动上限、R1–R7 门禁 | 是 |
| **单期风格卡模板** | `studio_kit/specs/style_card.example.json` | 每期自由定义的 2–3 种视觉空间、H-31 字体分工、运动语言与口播位策略 | 是 |
| **私有频道配置与资产** | 仓外本地目录（如 `my_workspace/channel_profile.json`） | 克隆音色模型、虚拟 IP 参考图、频道规范与 Bad Case 库、私有素材 `manifest.json` | 否 |
| **本地拆解与学习产物** | `runs/`、`out/`、`etudes/`、`~/.cache/video-rea-studio/`（均不入仓） | 含第三方版权的对标原片、本地登录 Cookie、渲染成品、历史临摹与已封存旧版 `_deprecated_v1/` | 否 |

> 具体到每条代码质量门禁与多 Agent 汇报规范，请参见 [AGENTS.md](AGENTS.md) 与 [SKILL.md](SKILL.md)。

---

## 六、License

本项目采用 [MIT License](LICENSE) 开源（Copyright (c) 2026 yuzhang-ai）。第三方参考视频、配乐及素材版权归原权利人所有；使用 `validate_manifest.py` 与 `release-pack --asset-manifest` 可自动追踪并导出所需 CC-BY 署名。
