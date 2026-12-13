<div align="center">

# rea-video-max

给知识视频创作者和开发者的开源拆解工作台，基于 [rea-video](https://github.com/JuneYaooo/rea-video) 扩展。

`拆解视频` · `拆解账号` · `持久登录拉片` · `原生帧率取证` · `Agent 驱动` · **v2.1.1**

[![License: MIT](https://img.shields.io/badge/LICENSE-MIT-EAB308?style=for-the-badge)](LICENSE)
[![Version](https://img.shields.io/badge/VERSION-v2.1.1-2563EB?style=for-the-badge)](https://github.com/yuzhang-ai/rea-video-max/tags)
[![Core Engine](https://img.shields.io/badge/CORE_ENGINE-rea--video-16A34A?style=for-the-badge)](https://github.com/JuneYaooo/rea-video)

[![Agent Ready](https://img.shields.io/badge/AGENT-CLAUDE_CODE_%C2%B7_CODEX_%C2%B7_ANTIGRAVITY-7C3AED?style=for-the-badge)](SKILL.md)

</div>

---

## 项目背景

**rea-video-max** 是基于开源项目 [rea-video](https://github.com/JuneYaooo/rea-video) 做的升级版工作台。底层的视频基础拆解引擎仍沿用 `rea-video`，在此之上补齐了创作者日常研究最常卡壳的环节：抖音/B 站持久登录拉片、本地 GPU 字幕与专有名词纠偏、长片文字动效追踪、多账号批量对比、原生帧率标尺取证，以及面向创作者和 Agent 的双层输出。

---

## 它能做什么？

### 01 · 拆解视频

一条高完播知识视频里，哪些信息靠画面讲清楚，哪些靠文字强调？关键结论出现时，镜头、旁白和音效是怎么配合的？

Agent 会结合镜头切点、入场节奏、声音能量和画面结构，整理出**三张人能直接看懂的表和一份风格总结**：

| 拆解结果 | 你能看到什么 |
| :--- | :--- |
| **节奏表** | 内容怎么分段、每段持续多久，何时切镜头、换素材、出关键词 |
| **音频表** | 旁白在哪里停顿或加速，背景音乐何时进入、压低或退出 |
| **音效表** | 哪一刻出现了什么音效，对应哪个画面动作或文字变化 |
| **风格总结** | 常用的构图、配色、排版与叙事方式，哪些手法贯穿全片 |

### 02 · 拆解账号

批量梳理一个或多个抖音、B 站账号，看清它们长期在做什么、哪类选题更容易跑出来：

- **内容分布**：各账号高频覆盖哪些主题，更常用真人口播、屏幕演示还是图文讲解。
- **单条表现**：逐条汇总可获取的播放量、点赞数，并与该账号中位数对比，找出表现突出的作品。
- **创作规律**：对照热门作品与普通作品，找出反复生效的开场、封面与节奏习惯，并标出反例。

> 说明：公开数据反映传播表现，无法据此可靠推算单条视频的实际收入。

### 03 · 持久登录，直接丢链接拉片

针对抖音、B 站链接难下、频繁掉登录的问题，项目内置了**独立可见浏览器登录辅助**：

- 复用本机已有的 Edge 或 Chrome 打开隔离窗口，扫码登录一次即可长期保留浏览器登录态与 Cookie；
- 登录缓存统一保存在仓外用户目录 `~/.cache/video-rea-studio/`，不进入 Git 仓库，也不在日志打印 Cookie 明文；
- 之后直接发单条视频链接或账号主页给 Agent，就能自动带登录态拉取视频和作品列表，省去每次找第三方解析站或手工导 Cookie 的麻烦。

---

## 真实拆解示例（已脱敏）

下面两份示例均由本工具链 `v2.1.1` 在真实样本上重跑实测生成，已移除原片画面、原文案、账号身份与链接，仅保留量化结构、节奏与声学数据：

| 示例 | 样本规模 | 包含内容 | 完整报告 |
| :--- | :--- | :--- | :--- |
| **单视频拆解** | 1 条 02:45 知识科普片（25 fps） | 节奏表、音频表、72 处独立音效表、风格总结、前 45 秒原生帧率取证 | [查看完整报告](examples/video_sample/README.md) |
| **多账号拆解** | 4 组同赛道账号 · 共 341 条作品 | 内容分布、单条表现与中位倍数、选题爆款率归因与低效反例 | [查看完整报告](examples/account_sample/README.md) |

**单视频节奏与运动图谱预览**（[看完整 4 维拆解 + 3 轨音频音效图](examples/video_sample/README.md)）：

![单视频节奏与运动图谱](examples/video_sample/assets/rhythm_map.png)

**多账号横向画像对比预览**（[看完整 341 条样本分析 + 选题爆款率图](examples/account_sample/README.md)）：

![多账号横向画像对比](examples/account_sample/assets/account_matrix.png)

---

## 怎么开始？

你不需要背命令行。把仓库克隆到本地后，让能访问本项目的 Agent 按 [Agent 使用说明](SKILL.md) 自检并配好环境即可开始。

直接把视频文件、视频链接或账号主页发给 Agent，说一句：

> 用 rea-video-max 拆解一下这个视频（或这个账号），给我节奏表、音频表、音效表和风格总结。

---

## 运行条件与现状

| 模块 | 运行依赖 | 当前状态 |
| :--- | :--- | :--- |
| **逐帧取证、运动分析、基础质检** | Python 3.10+、FFmpeg | 开箱即用 |
| **完整单视频拆解与账号拆解** | 开源引擎 [rea-video](https://github.com/JuneYaooo/rea-video)（在线链接与持久登录需可选 `[browser]` 扩展） | `rea-studio doctor` 自动检测并提示安装 |
| **进阶视频制作组件（实验性）** | Node.js + npm（见 [studio_kit/](studio_kit/README.md)） | 独立附带，按需试用，不影响拆解功能 |

---

<div align="center">

[单视频示例](examples/video_sample/README.md) · [多账号示例](examples/account_sample/README.md) · [Agent 使用说明](SKILL.md) · [视频制作工具箱](studio_kit/README.md) · [MIT 许可](LICENSE)

</div>
