"""Packager for P1 v2 `breakdown_tasks.json` and `我们的拆解.md` (Rhythm/Structure + 4-Layer Production + Appendix)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from video_rea_studio.rhythm_engine import format_mmss


def build_breakdown_tasks_v2(
    run_dir: Path,
    asset_pack: dict[str, Any],
    prosody_data: dict[str, Any],
    boundary_candidates: list[dict[str, Any]],
    four_layer: dict[str, Any],
    human_feel: dict[str, Any],
    *,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create or refresh `breakdown_tasks.json` while preserving any Agent-filled judgments."""
    ingest = asset_pack.get("ingest") or {}
    pacing = asset_pack.get("pacing_profile") or {}
    duration = float(pacing.get("total_duration") or ingest.get("duration") or 0.0)
    prev = existing or {}

    timeline_lines = [
        {
            "t": format_mmss(float(r.get("start") or 0.0)),
            "start_s": round(float(r.get("start") or 0.0), 2),
            "end_s": round(float(r.get("end") or 0.0), 2),
            "text": str(r.get("text") or ""),
            "rate": (r.get("prosody") or {}).get("rate"),
            "pause_s": r.get("pause_before_s"),
        }
        for r in (prosody_data.get("lines") or [])
    ]

    return {
        "schema": "video-rea-studio.breakdown_tasks.v2",
        "instructions": (
            "按下方 5 项字段说明填写本文件，然后运行 `rea-studio breakdown <run_dir>` 生成《我们的拆解.md》与《节奏谱.png》。\n"
            "1. segments：按实际内容分段（8 分钟片通常 8–14 段，短视频 3–5 段），结合 boundary_candidates 拍板起止秒数；"
            "填 title / role / persuasion / evidence / transition_to_next（用自己的话转述，不照录原文案）。时间和占比由工具算。\n"
            "2. structure_skeleton：用一行箭头写出结构骨架（如「点题 → 起名 → 定位 → 总览 → 展开 → 案例 → 成本 → 边界 → 署名」）。\n"
            "3. rehooks：标注重新抓注意力的时间点、类型（新问题/比喻/亮数字/讲故事/画面大变化）和简短说明。\n"
            "4. rhythm_rules：基于工具实测数据回答 6 个节奏规律问题。\n"
            "5. production_notes：补充四层制作中需要看图的 Agent 判断（内容-画面对应规律、典型镜头图层结构、文字投影发光材质、动效先后顺序）及 5–10 条可收录效果条目。"
        ),
        "meta": {
            "run_dir": run_dir.name,
            "title": str((prev.get("meta") or {}).get("title") or run_dir.name),
            "original_source": ingest.get("original_source"),
            "duration_s": round(duration, 2),
            "duration_label": format_mmss(duration),
            "resolution": f"{ingest.get('work_width')}x{ingest.get('work_height')}",
            "shot_count": pacing.get("shot_count"),
        },
        "boundary_candidates": boundary_candidates,
        "four_layer_measured": four_layer,
        "human_feel_measured": human_feel,
        "timeline_context": timeline_lines,
        # Agent-editable fields (preserved across refreshes)
        "structure_skeleton": str(prev.get("structure_skeleton") or ""),
        "segments": list(prev.get("segments") or []),
        "rehooks": list(prev.get("rehooks") or []),
        "rhythm_rules": dict(
            prev.get("rhythm_rules")
            or {
                "fast_slow_alternation": "",
                "boundary_signal_summary": "",
                "rehook_interval_analysis": "",
                "music_usage_pattern": "",
                "speech_rate_changes": "",
                "reusable_rules": [],
            }
        ),
        "production_notes": dict(
            prev.get("production_notes")
            or {
                "visual_types_by_segment": [],
                "content_to_visual_rules": [],
                "layer_anatomy_examples": [],
                "text_fx_layers": "",
                "motion_sequencing_examples": [],
                "effect_library_entries": [],
            }
        ),
    }


def _pct_str(ratio: float | None) -> str:
    if ratio is None:
        return "-"
    return f"{float(ratio) * 100:.1f}%"


def _esc(val: Any) -> str:
    return str(val if val is not None else "-").replace("|", "\\|").replace("\n", " ")


def render_our_breakdown_v2_markdown(
    asset_pack: dict[str, Any],
    tasks: dict[str, Any],
    segments_measured: list[dict[str, Any]],
    segment_warnings: list[str],
    boundary_candidates: list[dict[str, Any]],
    four_layer: dict[str, Any],
    human_feel: dict[str, Any],
) -> str:
    """Render complete v2 `我们的拆解.md` (Part 1: Rhythm/Structure, Part 2: 4-Layer Production, Appendix)."""
    meta = tasks.get("meta") or {}
    ingest = asset_pack.get("ingest") or {}
    pacing = asset_pack.get("pacing_profile") or {}
    duration = float(meta.get("duration_s") or pacing.get("total_duration") or ingest.get("duration") or 0.0)
    title = str(meta.get("title") or meta.get("run_dir") or "参考视频").strip()
    orient = "横屏" if int(ingest.get("work_width") or 1920) >= int(ingest.get("work_height") or 1080) else "竖屏"
    skeleton = str(tasks.get("structure_skeleton") or "").strip()
    rehooks = list(tasks.get("rehooks") or [])
    rr = tasks.get("rhythm_rules") or {}
    pnotes = tasks.get("production_notes") or {}

    has_agent = bool(segments_measured or skeleton or rehooks)
    lines: list[str] = [
        f"# 我们的拆解｜{title}",
        "",
        f"> **样本信息〔工具测量〕**：{orient} `{ingest.get('work_width')}×{ingest.get('work_height')}`，全长 `{format_mmss(duration)}`（`{duration:.1f}s`），共 `{pacing.get('shot_count')}` 镜；来源 `{ingest.get('original_source')}`。",
        f"> **口径与版权说明**：{'本文严格区分 **〔工具测量〕** 与 **〔Agent 判断〕**；' if has_agent else '当前仅含 **〔工具测量〕**，等待填写 `breakdown_tasks.json` 后生成 Agent 判断；'}仅记录结构、节奏与制作做法，用自己的话转述，不整句照录原文案。",
    ]
    for w in segment_warnings:
        lines.append(f"> **分段校验提醒〔工具测量〕**：{w}")

    # =========================================================================
    # PART 1: RHYTHM & STRUCTURE (P1-1)
    # =========================================================================
    lines.extend(["", "---", "", "## 第一部分 · 节奏与结构（最重要）", "", "### 1.1 第 1 层 · 大结构（每段在干什么）", ""])
    if segments_measured:
        lines.extend([
            "| 时间〔工具测量〕 | 段落〔Agent 判断〕 | 这段的作用〔Agent 判断〕 | 说服逻辑〔Agent 判断〕 | 用什么撑〔Agent 判断〕 | 怎么接到下一段〔Agent 判断〕 | 时长占比〔工具测量〕 |",
            "| --- | --- | --- | --- | --- | --- | ---: |",
        ])
        for row in segments_measured:
            lines.append(
                f"| {row['time_range']} | {_esc(row['title'])} | {_esc(row['role'])} | {_esc(row['persuasion'])} | "
                f"{_esc(row['evidence'])} | {_esc(row['transition_to_next'])} | {row['share_label']} |"
            )
    else:
        lines.append("> 〔待填写〕请 Agent 参考下方工具候选换段点填写 `breakdown_tasks.json -> segments` 后重跑 `rea-studio breakdown <run_dir>`。")

    lines.append("")
    if skeleton:
        lines.append(f"**结构骨架〔Agent 判断〕**：`{skeleton}`")
    else:
        lines.append("**结构骨架〔Agent 判断〕**：（待填写）")

    # Layer 2: Rhythm chart + per-segment stats + boundary candidates
    lines.extend(["", "### 1.2 第 2 层 · 节奏谱与每段实测统计（〔工具测量〕）", "", "![节奏谱](节奏谱.png)", ""])
    if segments_measured:
        lines.extend([
            "| 段落 | 时长〔工具测量〕 | 占比〔工具测量〕 | 切镜/分〔工具测量〕 | 画面变化/分〔工具测量〕 | 字/分〔工具测量〕 | 配乐占比〔工具测量〕 | 段首停顿〔工具测量〕 | 新文字条数〔工具测量〕 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in segments_measured:
            lp = f"{row['leading_pause_s']}s" if row["leading_pause_s"] > 0 else "-"
            lines.append(
                f"| {_esc(row['title'])} | {row['duration_s']}s | {row['share_label']} | {row['cuts_per_min']} | "
                f"{row['visual_changes_per_min']} | {row['chars_per_min']} | {row['music_ratio_pct']}% | {lp} | {row['new_text_count']} |"
            )
    if rehooks:
        lines.extend(["", "**再钩点清单（〔Agent 判断〕，已标在节奏谱最底轨）**："])
        for rh in sorted(rehooks, key=lambda r: float(r.get("t") or 0.0)):
            lines.append(f"- `{format_mmss(float(rh.get('t') or 0.0))}` **[{_esc(rh.get('type'))}]**：{_esc(rh.get('note'))}")

    if boundary_candidates:
        top_cands = sorted(boundary_candidates, key=lambda c: (-int(c["signal_count"]), float(c["t"])))[:12]
        top_cands.sort(key=lambda c: float(c["t"]))
        cand_str = "；".join(f"`{c['time_label']}`（{'+'.join(c['signals'])}）" for c in top_cands)
        lines.extend(["", f"- **〔工具测量〕多信号共振换段候选**（共检出 `{len(boundary_candidates)}` 处，列举代表性节点）：{cand_str}"])

    # Layer 3: Rhythm rules
    lines.extend(["", "### 1.3 第 3 层 · 节奏规律（〔Agent 判断，以第 2 层实测数据为依据〕）", ""])
    rule_items = [
        ("1. 快慢怎么交替", rr.get("fast_slow_alternation")),
        ("2. 换段时用什么信号", rr.get("boundary_signal_summary")),
        ("3. 再钩的间隔", rr.get("rehook_interval_analysis")),
        ("4. 配乐怎么用", rr.get("music_usage_pattern")),
        ("5. 语速怎么变", rr.get("speech_rate_changes")),
    ]
    if any(v for _, v in rule_items) or rr.get("reusable_rules"):
        for label, val in rule_items:
            lines.append(f"- **{label}**：{val or '（待补充）'}")
        reusable = list(rr.get("reusable_rules") or [])
        if reusable:
            lines.append("- **6. 可以照搬的节奏规律**：")
            for idx_r, rule in enumerate(reusable, start=1):
                lines.append(f"  {idx_r}. {rule}")
    else:
        lines.append("> 〔待填写〕请 Agent 结合上方节奏谱与每段实测统计填写 `breakdown_tasks.json -> rhythm_rules`。")

    # =========================================================================
    # PART 2: FOUR-LAYER PRODUCTION BREAKDOWN (P1-2)
    # =========================================================================
    vis = four_layer["visual"]
    txt = four_layer["text"]
    snd = four_layer["sound"]
    mot = four_layer["motion"]

    lines.extend(["", "---", "", "## 第二部分 · 四层制作拆解（按段落对齐，可直接用于制作）"])

    # 2.1 Visual layer
    lines.extend(["", "### 2.1 画面层", ""])
    mix_txt = " + ".join(f"{m['label_zh']} {_pct_str(m['ratio'])} ({m['seconds']}s)" for m in (vis.get("production_mix") or [])) or "-"
    grounds_txt = "、".join(f"`{g}`" for g in (vis.get("top_grounds") or [])) or "无代码渲染场景"
    pal_txt = "、".join(f"`{p['hex']}`" for p in (vis.get("top_palette") or [])[:6]) or "-"
    v_by_seg = list(pnotes.get("visual_types_by_segment") or [])
    defer_unreviewed_mix = (not vis.get("review_applied")) and bool(v_by_seg)

    if vis.get("review_applied"):
        lines.append(f"- **① 画面构成统计〔Agent 复核〕**：{mix_txt}")
    elif not defer_unreviewed_mix:
        lines.append(f"- **① 画面构成统计〔工具测量，未复核，常把真人出镜误判，仅供参考〕**：{mix_txt}")
    else:
        lines.append("- **① 画面类型清单〔Agent 看图判断〕**：见下表（未复核的原始像素信号猜测已移至文末附录，避免与看图结果冲突）")
    lines.append(
        f"- **④ 主色板与底色〔工具测量 · `frames/scenes.json`〕**：共识别 `{vis.get('rendered_scene_count', 0)}` 个代码/版式渲染场景（其中 `{vis.get('glow_scene_count', 0)}` 个带局部光晕）；高频底色：{grounds_txt}；主色板：{pal_txt}"
    )
    if v_by_seg:
        lines.extend(["", "| 画面类型〔Agent 判断〕 | 用在哪几段 | 对应画面做法 |", "| --- | --- | --- |"])
        for item in v_by_seg:
            lines.append(f"| {_esc(item.get('type'))} | {_esc(item.get('segments'))} | {_esc(item.get('note'))} |")
    c2v = list(pnotes.get("content_to_visual_rules") or [])
    if c2v:
        lines.append("")
        lines.append("**② 内容与画面的对应规律〔Agent 判断〕**：")
        for r in c2v:
            lines.append(f"- {r}")
    layers_ex = list(pnotes.get("layer_anatomy_examples") or [])
    if layers_ex:
        lines.extend([
            "",
            "**③ 典型镜头图层结构（后景 / 中景 / 前景 / 暗角 / 光晕）〔Agent 判断 + `frames/` 测量〕**：",
            "",
            "| 参考镜头 / 段落 | 后景 / 底色 | 中景主体 | 前景与文字 | 暗角 / 光晕 / 景深 | 截图路径 |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for ex in layers_ex:
            lines.append(
                f"| {_esc(ex.get('shot_ref'))} | {_esc(ex.get('background'))} | {_esc(ex.get('midground'))} | "
                f"{_esc(ex.get('foreground'))} | {_esc(ex.get('vignette_glow'))} | `{_esc(ex.get('image'))}` |"
            )

    # 2.2 Text layer
    lines.extend(["", "### 2.2 文本层", ""])
    dstat = txt.get("dedup_stats") or {}
    raw_frags = int(dstat.get("raw_fragments") or txt.get("total_cues", 0))
    hud_col = int(dstat.get("hud_collapsed") or 0)
    bg_code = int(dstat.get("bg_code_filtered") or 0)
    dedup_bits: list[str] = []
    if raw_frags > int(txt.get("total_cues", 0)):
        dedup_bits.append(f"由 `{raw_frags}` 处采样碎片按内容+位置+时间连续去重合并")
    if hud_col > 0:
        dedup_bits.append(f"折叠常驻时码 HUD `{hud_col}` 处")
    if bg_code > 0:
        dedup_bits.append(f"剔除背景滚动代码墙纹理 `{bg_code}` 行")
    dedup_bits.append(f"`overlays.ass`：{'有' if txt.get('has_overlays_ass') else '无，长片使用降采样 OCR'}")
    lines.append(
        f"- **① 文字条目总量〔工具测量 · 去重合并后〕**：有效保留 **`{txt.get('total_cues', 0)}` 条**（{'；'.join(dedup_bits)}）"
    )
    by_k = txt.get("by_kind") or {}
    if by_k:
        lines.extend(["", "| 层级〔工具测量 · 去重后〕 | 条数 | 主要位置 | 颜色 / 样式摘要 |", "| --- | ---: | --- | --- |"])
        for k_name, info in sorted(by_k.items(), key=lambda kv: kv[1]["count"], reverse=True):
            top_b = "、".join(f"{bk}×{bv}" for bk, bv in sorted((info.get("bands") or {}).items(), key=lambda kv: kv[1], reverse=True)[:2])
            top_f = "、".join(f"{fk}×{fv}" for fk, fv in sorted((info.get("fills") or {}).items(), key=lambda kv: kv[1], reverse=True)[:3])
            st_s = "；".join((info.get("styles") or [])[:2])
            style_col = "；".join(x for x in (top_f, st_s) if x) or "-"
            lines.append(f"| {_esc(k_name)} | {info['count']} | {_esc(top_b)} | {_esc(style_col)} |")
    ai_c = txt.get("anim_in_counts") or {}
    ao_c = txt.get("anim_out_counts") or {}
    if ai_c or ao_c:
        ai_s = "、".join(f"{k}×{v}" for k, v in sorted(ai_c.items(), key=lambda kv: kv[1], reverse=True)[:5]) or "未检出"
        ao_s = "、".join(f"{k}×{v}" for k, v in sorted(ao_c.items(), key=lambda kv: kv[1], reverse=True)[:5]) or "未检出"
        lines.append(f"- **② 入场 / 出场统计〔工具测量〕**：入场：{ai_s}；出场：{ao_s}")
    else:
        lines.append("- **② 入场 / 出场统计〔工具测量〕**：长视频采用降采样 OCR，未逐帧追踪单条文字入出场动画（短片原生 OCR 具备该项统计）。")
    if pnotes.get("text_fx_layers"):
        lines.append(f"- **③ 特效层次（描边 / 投影 / 内外发光 / 材质 / 装饰）〔Agent 判断〕**：{pnotes['text_fx_layers']}")

    # 2.3 Sound layer
    lines.extend(["", "### 2.3 声音层", ""])
    duck = snd.get("ducking") or {}
    if duck.get("measured"):
        v_sec = duck.get("voice_seconds")
        s_sec = duck.get("solo_music_seconds")
        sample_note = (
            f"（⚠️ 纯配乐无人声样本仅 `{s_sec}s`，样本量偏小，**仅供参考**）"
            if duck.get("low_sample_warning")
            else f"（样本量：有人声 `{v_sec}s` / 纯配乐 `{s_sec}s`）"
        )
        duck_txt = (
            f"按 `{duck.get('window_s', 0.5)}s` 窗口在分轨上实测：有人声时配乐均电平 `{duck['music_with_voice_db']} dB`（`{v_sec}s`），"
            f"纯配乐无人声时 `{duck['music_without_voice_db']} dB`（`{s_sec}s`）→ "
            f"**人声进入时配乐约压低 `{duck['ducking_db']} dB`**{sample_note}"
        )
    else:
        duck_txt = str(duck.get("reason") or "未测量")
    sfx_types_txt = "、".join(f"{k}×{v}" for k, v in sorted((snd.get("sfx_by_type") or {}).items(), key=lambda kv: kv[1], reverse=True)) or "无"
    sfx_trig_txt = "、".join(f"{k}×{v}" for k, v in sorted((snd.get("sfx_triggers") or {}).items(), key=lambda kv: kv[1], reverse=True)[:5]) or "无"
    mus_basis = str(snd.get("music_ratio_basis") or "有效配乐段总时长 / 全片时长")
    lines.extend([
        f"- **① 三层时长与占比〔工具测量〕**：人声占 **`{snd.get('voice_ratio_pct')}%`**｜配乐占 **`{snd.get('music_ratio_pct')}%`**（`{snd.get('music_seconds', '-')}s`，`{snd.get('tempo_bpm') or '-'} BPM`，`{snd.get('musical_key') or '-'}`；口径：{mus_basis}）｜音效共 **`{snd.get('sfx_count', 0)}` 处**",
        f"- **② 声音让位关系〔工具测量 · 分轨电平差〕**：{duck_txt}",
        f"- **③ 音效类型与触发画面〔工具测量 · `rea/video/sound.md`〕**：类型分布：{sfx_types_txt}；触发来源：{sfx_trig_txt}（独立试听片见 `rea/sfx/`）",
    ])

    # 2.4 Motion layer
    lines.extend(["", "### 2.4 动效层", ""])
    tr_txt = "、".join(f"{k}×{v}" for k, v in sorted((mot.get("transitions") or {}).items(), key=lambda kv: kv[1], reverse=True)) or "-"
    cam_txt = "、".join(f"{k}×{v}" for k, v in sorted((mot.get("camera_support") or {}).items(), key=lambda kv: kv[1], reverse=True)) or "-"
    sm = mot.get("scene_motion") or {}
    ss = mot.get("speech_sync") or mot.get("word_sync") or {}

    lines.extend([
        f"- **① 转场 / 运镜 / 场景运动统计〔工具测量〕**：转场：{tr_txt}；机位：{cam_txt}；代码渲染场景内运镜：缩放 `{sm.get('zoom', 0)}` / 平移 `{sm.get('pan', 0)}` / 稳态 `{sm.get('static', 0)}`",
        f"- **② 句级与字级同步（实测 vs 随机基线）〔工具测量〕**：{ss.get('verdict') or '未测量'}",
    ])
    if ss.get("measured"):
        s_sync = ss.get("sentence_sync") or {}
        w_sync = ss.get("word_sync") or {}
        lines.extend([
            "",
            "| 对齐窗口〔工具测量〕 | 实测命中比例 | 随机时间点基线 | 高于随机差值 |",
            "| --- | ---: | ---: | ---: |",
        ])
        if s_sync:
            lines.append(
                f"| **落在句子开头 ±{s_sync['tolerance_s']}s** | **`{_pct_str(s_sync['measured_ratio'])}`** ({s_sync['hits']}/{s_sync['total']}) | "
                f"`{_pct_str(s_sync['random_ratio'])}` | **`{s_sync['lift_pct']:+.1f}` 百分点** |"
            )
        for wk, wlbl in (("tol_0_15s", "落在字起始 ±0.15s"), ("tol_0_05s", "落在字起始 ±0.05s")):
            wrow = w_sync.get(wk)
            if wrow:
                lines.append(
                    f"| {wlbl} | `{_pct_str(wrow['measured_ratio'])}` ({wrow['hits']}/{wrow['total']}) | "
                    f"`{_pct_str(wrow['random_ratio'])}` | `{wrow['lift_pct']:+.1f}` 百分点 |"
                )

    sync_examples = list(ss.get("examples") or [])
    if sync_examples:
        lines.extend([
            "",
            "**句子开头对上画面变化的代表性例子〔工具测量〕**：",
            "",
            "| 时间点〔工具测量〕 | 帧号 | 镜号 | 对上的句子开头（定位） | 偏差 | 参考帧 |",
            "| --- | ---: | ---: | --- | ---: | --- |",
        ])
        for ex in sync_examples[:5]:
            sign = "+" if float(ex["offset_s"]) >= 0 else ""
            cue_txt = ex.get("sentence_cue") or ex.get("word") or "-"
            lines.append(
                f"| `{ex['time_label']}` | @{ex.get('frame') or '-'} | #{ex.get('shot_index')} | 「{_esc(cue_txt)}」 | "
                f"{sign}{ex['offset_s']:.3f}s | `{ex.get('first_frame') or '-'}` |"
            )

    seq_ex = list(pnotes.get("motion_sequencing_examples") or [])
    if seq_ex:
        lines.extend(["", "**③ 谁先动谁后动（同镜多元素出现顺序）〔Agent 判断 · 看 `shots/*_strip.jpg`〕**："])
        for s_item in seq_ex:
            lines.append(f"- {s_item}")

    # 2.5 Effect library entries
    lines.extend(["", "### 2.5 可收入我们效果库的效果条目（5–10 条 · 〔Agent 判断〕）", ""])
    eff_list = list(pnotes.get("effect_library_entries") or [])
    if eff_list:
        lines.extend([
            "| # | 效果名称 | 用在什么内容上 | 做法（框架与动效函数） | 参考镜头截图 |",
            "| ---: | --- | --- | --- | --- |",
        ])
        for idx_e, ef in enumerate(eff_list, start=1):
            lines.append(
                f"| {idx_e} | **{_esc(ef.get('name'))}** | {_esc(ef.get('use_case'))} | "
                f"{_esc(ef.get('implementation'))} | `{_esc(ef.get('reference_image'))}` |"
            )
    else:
        lines.append("> 〔待填写〕请 Agent 参考 `rea/video/remake.md` 与分镜截图在 `breakdown_tasks.json -> production_notes.effect_library_entries` 填入 5–10 条效果条目。")

    # =========================================================================
    # APPENDIX: HUMAN-FEEL METRICS (P1-5 #6)
    # =========================================================================
    lines.extend(["", "---", "", "## 附录 · 活人感可量化指标（P1-5 · 〔工具测量〕）", ""])
    if not human_feel.get("has_speech"):
        lines.append("- 本片无口播对白。")
    else:
        sc = human_feel["sentence_chars"]
        fp = human_feel["first_person_judgments"]
        nm = human_feel["numbers"]
        si = human_feel["self_intro"]
        ps = human_feel["prosody_summary"]
        intro_txt = (
            "；".join(f"`{m['time']}`（{m['start_s']}s，「{m['matched']}」）" for m in si["matches"])
            if si.get("found")
            else "未检出明显自我介绍/署名句"
        )
        pitch_txt = (
            f"中位基频 `{ps['f0_median_hz']} Hz`，句内起伏中位数 `{ps['range_st_median']} 半音`（基于 `vocals.wav`）"
            if human_feel.get("pitch_measured") and ps.get("range_st_median") is not None
            else "**没有分离人声，音调不可信**"
        )
        fp_samples_txt = "、".join(f"{x['time']}「{x['cue']}」" for x in fp["samples"][:4]) or "无"
        nm_samples_txt = "、".join(nm["tokens"][:8]) or "无"
        lines.extend([
            "| 指标〔工具测量〕 | 实测结果 |",
            "| --- | --- |",
            f"| 每句字数（按停顿分句） | 中位数 **`{sc['median']}` 字**（均值 `{sc['mean']}` 字）；5–15 字占 **`{sc['in_5_15_ratio'] * 100:.1f}%`**（{sc['in_5_15_count']}/{human_feel['clause_count']} 句） |",
            f"| 带「我」的判断句数 | **`{fp['count']}` 句**（占 `{fp['ratio'] * 100:.1f}%`）；例：{fp_samples_txt} |",
            f"| 全片数字个数 | **`{nm['count']}` 个**（约 `{nm['per_minute']}` 个/分钟）；例：{nm_samples_txt} |",
            f"| 自我介绍时间点 | {intro_txt} |",
            f"| 语速 / 停顿 / 音调（`rea_video.prosody`） | 语速中位 `{ps['rate_median']} 字/秒`，停顿≥0.5s `{ps['pause_ge_0_5s_count']}` 处（最长 `{ps['max_pause_s']}s`）；{pitch_txt} |",
        ])
        if human_feel.get("fastest_5"):
            lines.extend([
                "",
                "| 回听定位〔工具测量〕 | #1 | #2 | #3 | #4 | #5 |",
                "| --- | --- | --- | --- | --- | --- |",
            ])

            def _pad(cells: list[str]) -> list[str]:
                return (cells + ["-"] * 5)[:5]

            f5 = _pad([f"`{x['time']}` {x['rate']}字/s（{x['cue']}）" for x in human_feel["fastest_5"]])
            s5 = _pad([f"`{x['time']}` {x['rate']}字/s（{x['cue']}）" for x in human_feel["slowest_5"]])
            p5 = _pad([f"`{x['time']}` 停{x['pause_before_s']}s（{x['cue']}）" for x in human_feel["longest_pauses_5"]])
            lines.append("| 语速最快 5 句 | " + " | ".join(f5) + " |")
            lines.append("| 语速最慢 5 句 | " + " | ".join(s5) + " |")
            lines.append("| 停顿最长 5 处 | " + " | ".join(p5) + " |")

    if defer_unreviewed_mix:
        lines.extend([
            "",
            f"- **未复核原始像素信号参考〔工具测量，常把真人出镜误判，仅供参考〕**：{mix_txt}",
        ])

    return "\n".join(lines) + "\n"


def save_breakdown_tasks(path: Path, tasks: dict[str, Any]) -> Path:
    """Persist `breakdown_tasks.json` cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
