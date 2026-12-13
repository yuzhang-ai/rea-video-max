"""Deliverable packaging: strictly separates measured tool forensics from Agent review judgments."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any


def _pct(ratio: float | None) -> str:
    if ratio is None:
        return "-"
    return f"{float(ratio) * 100:.1f}%"


def _format_mix_line(mix_items: list[dict[str, Any]] | None) -> str:
    if not mix_items:
        return "待测量"
    return " + ".join(f"{m['label_zh']} {_pct(m['ratio'])} ({m['seconds']}s)" for m in mix_items)


def _render_runtime_section(runtime_profile: dict[str, Any] | None) -> list[str]:
    if not runtime_profile or not runtime_profile.get("stages"):
        return []
    gpu = runtime_profile.get("gpu_name") or "未检出 NVIDIA GPU"
    peak = runtime_profile.get("overall_peak_vram_mb")
    peak_txt = f"{peak:.1f} MiB" if isinstance(peak, (int, float)) else "-"
    bv = runtime_profile.get("baseline_vram_mb")
    bv_txt = f"{bv:.1f} MiB" if isinstance(bv, (int, float)) else "-"
    total_s = runtime_profile.get("total_seconds", "-")
    stage_sum = runtime_profile.get("stage_sum_seconds")
    wall_s = runtime_profile.get("wall_seconds")
    dur_note = (
        f"实测总耗时 `{total_s}s`（含并行阶段，各步单计之和 `{stage_sum}s`）"
        if isinstance(wall_s, (int, float)) and isinstance(stage_sum, (int, float)) and abs(stage_sum - wall_s) > 1.0
        else f"累计耗时 `{total_s}s`"
    )
    lines = [
        "",
        "### 1.1 运行耗时与硬件资源监控（〔工具测量〕）",
        f"- **硬件环境**: `{gpu}` | 基准显存 `{bv_txt}` | 全流程显存峰值 `{peak_txt}` | {dur_note}",
        "",
        "| 步骤 | 耗时 | 执行设备 | 峰值显存 (MiB) | 状态 | 说明 |",
        "| --- | ---: | --- | ---: | --- | --- |",
    ]
    for st in runtime_profile["stages"]:
        pv = f"{st['peak_vram_mb']:.1f}" if isinstance(st.get("peak_vram_mb"), (int, float)) else "-"
        note = str(st.get("note") or "-").replace("|", "\\|")
        lines.append(
            f"| {st['stage']} | {st['elapsed_seconds']}s | {st['device']} | {pv} | {st['status']} | {note} |"
        )
    return lines


def _render_agent_review_section(asset_pack: dict[str, Any]) -> list[str]:
    prov = asset_pack.get("provenance") or {}
    has_review = bool(prov.get("has_agent_review"))
    lines = [
        "",
        "## 7. Agent 复核判断（以下内容全部为〔Agent 判断〕，非工具自动测量）",
    ]
    if not has_review:
        lines.append("> 〔未复核〕本次报告仅包含工具自动测量与规则统计；尚未应用 `review_pack.json` 人工/Agent 看图判断。")
        return lines

    pacing = asset_pack.get("pacing_profile") or {}
    hook = asset_pack.get("hook_forensics") or {}
    acts = asset_pack.get("narrative_acts") or []
    shots = asset_pack.get("shots") or []
    meth = asset_pack.get("reusable_methodology") or {}

    reviewed_mix = pacing.get("reviewed_production_mix")
    if reviewed_mix:
        lines.extend([
            "",
            "### 7.1 〔Agent 判断〕制作构成看图修正",
            f"- **复核后构成占比**: {_format_mix_line(reviewed_mix)}",
            f"- *对照工具原始信号测量*: {_format_mix_line(pacing.get('signal_production_mix'))}",
        ])

    if hook.get("agent_formula") or hook.get("agent_diagnosis") or hook.get("agent_scores"):
        lines.extend([
            "",
            "### 7.2 〔Agent 判断〕开头 Hook 主观定性拆解",
            f"- **〔Agent 判断〕归类公式**: `{hook.get('agent_formula') or '-'}`",
            f"- **〔Agent 判断〕诊断结论**: {hook.get('agent_diagnosis') or '-'}",
        ])
        if hook.get("agent_scores"):
            score_bits = [f"{d['name_zh']}={hook['agent_scores'].get(d['key'], '-')}" for d in hook.get("rubric_dimensions") or []]
            lines.append(f"- **〔Agent 判断〕五维主观笔记**: {' | '.join(score_bits)} *（说明：单视频不输出孤立总分；跨片量化对比请使用 `rea-studio hook-compare` 至少对照 3 条视频）*")

    reviewed_acts = [a for a in acts if a.get("agent_summary") or a.get("agent_role_tag")]
    if reviewed_acts:
        lines.extend([
            "",
            "### 7.3 〔Agent 判断〕段落级叙事功能总结",
            "| 阶段 | 时段 | 〔Agent 判断〕功能标签 | 〔Agent 判断〕段落总结 |",
            "| --- | --- | --- | --- |",
        ])
        for a in reviewed_acts:
            summ = str(a.get("agent_summary") or "-").replace("|", "\\|")
            tag = str(a.get("agent_role_tag") or "-").replace("|", "\\|")
            lines.append(f"| {a['title']} | {a['start']:.2f}–{a['end']:.2f}s | {tag} | {summ} |")

    reviewed_shots = [
        s for s in shots
        if s.get("production_source") == "review" or (s.get("visual_summary") and s.get("visual_summary_source") == "agent_review") or s.get("narrative_function_tag")
    ]
    if reviewed_shots:
        lines.extend([
            "",
            "### 7.4 〔Agent 判断〕镜头级复核修正记录",
            "| 镜号 | 〔工具测量〕信号判定 | 〔Agent 判断〕复核分类 | 〔Agent 判断〕功能标签 | 〔Agent 判断〕镜头观察备注 |",
            "| --- | --- | --- | --- | --- |",
        ])
        for s in reviewed_shots:
            sig_txt = f"{s.get('signal_production_label_zh')} ({s.get('signal_production_confidence', 0):.2f})"
            rev_txt = f"{s['production_label_zh']} ({s['production_confidence']:.2f})" if s.get("production_source") == "review" else "-"
            ntag = str(s.get("narrative_function_tag") or "-").replace("|", "\\|")
            note = str(s.get("visual_summary") or s.get("narrative_point") or "-").replace("|", "\\|")
            lines.append(f"| #{s['index']} | {sig_txt} | {rev_txt} | {ntag} | {note} |")

    if meth and any(meth.values()):
        lines.extend(["", "### 7.5 〔Agent 判断〕可复用方法论摘要"])
        if meth.get("core_structure_summary"):
            lines.append(f"- **〔Agent 判断〕结构公式**: {meth['core_structure_summary']}")
        if meth.get("sound_design_recipe"):
            lines.append(f"- **〔Agent 判断〕声音设计思路**: {meth['sound_design_recipe']}")
        if meth.get("visual_execution_recipe"):
            lines.append(f"- **〔Agent 判断〕视觉执行思路**: {meth['visual_execution_recipe']}")
        for item in meth.get("why_it_retains") or []:
            lines.append(f"- **〔Agent 判断〕留存归因**: {item}")

    return lines


def render_deconstruct_markdown(asset_pack: dict[str, Any]) -> str:
    """Render concise Stage-1 Markdown report with clear measurement vs Agent provenance."""
    meta = asset_pack.get("meta") or {}
    prov = asset_pack.get("provenance") or {}
    ingest = asset_pack.get("ingest") or {}
    audio = asset_pack.get("audio_profile") or {}
    pacing = asset_pack.get("pacing_profile") or {}
    hook = asset_pack.get("hook_forensics") or {}
    copy = asset_pack.get("copywriting_pack") or {}
    pkg = asset_pack.get("packaging_pack") or {}
    shots = asset_pack.get("shots") or []
    acts = asset_pack.get("narrative_acts") or []
    warnings = asset_pack.get("warnings") or []

    status_note = (
        "含 **第 1–6 节〔工具测量〕** 与 **第 7 节〔Agent 复核判断〕**；两部分来源严格隔离。"
        if prov.get("has_agent_review")
        else "本次仅含 **〔工具测量〕** 自动检测结果，尚未执行 Agent 看图复核。"
    )

    lines: list[str] = [
        "# 参考视频逆向拆解报告（Video-REA-Studio Stage 1）",
        "",
        f"> **数据来源口径**：{status_note}",
    ]
    if warnings:
        lines.append("> **执行异常 / 降级 / 清洗提示**：")
        for w in warnings:
            lines.append(f"> - {w}")

    unreviewed_mix_warn = (
        ""
        if prov.get("has_agent_review")
        else " *（⚠️ 未复核，常把真人出镜误判，仅供参考）*"
    )
    lines.extend([
        "",
        "## 1. 视频概览与基础信号（〔工具测量〕）",
        f"- **原始输入**: `{ingest.get('original_source')}` ({ingest.get('raw_width')}×{ingest.get('raw_height')}, {ingest.get('duration')}s, {ingest.get('fps')} fps)",
        f"- **工作画面**: {ingest.get('work_width')}×{ingest.get('work_height')}（{'已自动裁切黑边/手机播放器外框' if ingest.get('cropped') else '原生构图保持'}）",
        f"- **〔工具测量〕信号分类构成**: {_format_mix_line(pacing.get('signal_production_mix'))}{unreviewed_mix_warn}",
        f"- **〔工具测量〕剪辑节奏**: {pacing.get('shot_count')} 镜 / {pacing.get('total_duration')}s，平均 `{pacing.get('avg_shot_s')}s/镜`，剪辑密度 `{pacing.get('cuts_per_minute')} 刀/分`",
        f"- **OCR 模式**: `{meta.get('ocr_strategy') or ('native_full' if meta.get('ocr_enabled') else 'off')}`",
    ])
    lines.extend(_render_runtime_section(asset_pack.get("runtime_profile")))

    lines.extend([
        "",
        "## 2. 开头钩子硬指标（〔工具测量 · 0–3s / 0–15s〕）",
        f"- **0–3s 切镜密度**: `{hook['window_3s']['shot_count']}` 镜 / `{hook['window_3s']['cut_count']}` 次切镜，平均镜长 `{hook['window_3s']['avg_shot_s']}s`，0–3.5s 音效 `{hook['window_3s']['sfx_count_0_3_5s']}` 处",
        f"- **BGM 入点**: {hook.get('bgm_entry_note')}",
        f"- **首句口播**: {('`' + hook['first_spoken_line'] + '` (' + str(hook.get('first_spoken_start_s')) + 's)') if hook.get('first_spoken_line') else '无口播（纯画面/音乐开场）'}",
        f"- **规则触发候选公式**: `{hook.get('candidate_formula')}` *(仅基于首句标点与关键词规则)*",
    ])

    stems_mode = str(audio.get("stems_mode") or meta.get("stems_mode") or ("full" if audio.get("bgm_wav") else "off"))
    if audio.get("bgm_wav"):
        stems_suffix = "（`--stems fast` 双轨快速分离：仅分人声与 BGM，**音效未分离**）" if stems_mode == "fast" else "（`--stems full` 三轨分离：人声/BGM/音效）"
        bgm_link = f"[audio_bgm.wav]({audio['bgm_wav']}) {stems_suffix}"
    else:
        bgm_link = "未启用 `--stems` 音轨分离（仅测得全局 BPM/调性）"

    beat_r = audio.get("cuts_on_beat_ratio")
    onset_r = audio.get("cuts_on_onset_ratio")
    if isinstance(beat_r, (int, float)) and isinstance(onset_r, (int, float)) and (onset_r - beat_r) >= 0.25:
        sync_gap_note = "两者相差较大说明剪辑主要跟着**口播重音/换气和画面音效**切镜，而不是严格按 BGM 固定拍子卡点。"
    else:
        sync_gap_note = "两者接近时说明画面切点与 BGM 节拍及瞬态重音同步程度一致；若踩强音远高于踩节拍，则剪辑以口播/音效触发为主。"

    lines.extend([
        "",
        "## 3. 声音、配乐与卡点工程（〔工具测量〕）",
        f"- **口播审计**: {audio.get('voice_truth_note')}",
        f"- **BGM 特征**: {'有BGM' if audio.get('music_present') else '无明显BGM'} | BPM `{audio.get('tempo_bpm') or '-'}` | 调性 `{audio.get('musical_key') or '-'}` | 律动强度 `{audio.get('beat_strength') or '-'}`",
        f"- **分离音轨**: {bgm_link}",
        f"- **音画同步**: 切点踩节拍比例 `{_pct(beat_r)}` | 切点踩强音/起音比例 `{_pct(onset_r)}`",
        "  - *指标说明*：**切点踩节拍**＝切镜点落在 BGM 固定拍子网格附近的比例；**切点踩强音/起音**＝切镜点落在任意瞬态能量突增（口播重音、音效起音、鼓点）附近的比例。" + sync_gap_note,
        f"- **音效事件**: 共检出 `{audio.get('sfx_count', 0)}` 处候选（其中视觉卡点对齐 `{audio.get('sfx_synced_count', 0)}` 处），见 `rea/sfx/`",
        "",
        "![音画时间轴与能量分布](audio_clean.png)",
        "",
        "## 4. 纯净口播逐字稿（〔工具测量 · faster-whisper ASR〕）",
    ])
    if copy.get("has_speech"):
        unit_note = "（按 Whisper 分段）" if copy.get("sentence_unit_basis") == "whisper_segments" else ""
        lines.extend([
            f"- **识别语言**: `{copy.get('detected_language')}` | 共 `{copy.get('segment_count')}` 段 / `{copy.get('char_count')}` 字 | 净语速 `{copy.get('chars_per_minute')} 字/分` | 句均 `{copy.get('avg_sentence_chars')} 字`{unit_note}",
            f"- **专有词/英文锚点**: {', '.join(copy.get('key_latin_terms') or []) or '无'}",
            "> 提示：长视频有同音错字（如人声/人生、帧/针、基建/机键等），引用前要核对。",
            "",
            "```text",
            copy.get("full_transcript") or "",
            "```",
            "",
            "- 完整文件: [speech/transcript.txt](speech/transcript.txt) | [speech/transcript_timestamped.txt](speech/transcript_timestamped.txt) | [speech/subtitles.srt](speech/subtitles.srt)",
        ])
    else:
        lines.append("- 本片无口播对白（已通过本地 Whisper ASR 验证）。")

    ui_filt_note = (
        f"，另过滤右侧抖音互动栏 UI 噪点 `{pkg.get('ui_filtered_count', 0)}` 处"
        if int(pkg.get("ui_filtered_count") or 0) > 0
        else ""
    )
    lines.extend([
        "",
        "## 5. 视觉包装与客观时间分段（〔工具测量〕）",
        f"- **屏幕文本元素**: 有效保留 `{pkg.get('clean_count', 0)}` 处（已过滤 OCR 低置信噪点 `{pkg.get('noise_filtered_count', 0)}` 处{ui_filt_note}）",
    ])
    for sline in pkg.get("summary_lines") or []:
        lines.append(f"- {sline}")

    if acts:
        lines.extend(["", "### 客观时段切片", "| 时段标签 | 时段 | 镜数 | 信号制作构成 | 段内实际口播（ASR） |", "| --- | --- | ---: | --- | --- |"])
        for act in acts:
            spk = (act.get("spoken_summary") or "（无语音）").replace("|", "\\|")
            if len(spk) > 75:
                spk = spk[:74] + "…"
            sig_modes = ", ".join(act.get("visual_modes_signal") or act.get("visual_modes") or [])
            lines.append(f"| {act['title']} | {act['start']:.2f}–{act['end']:.2f}s | {act['shot_count']} | {sig_modes} | {spk} |")

    lines.extend([
        "",
        "## 6. 逐镜时间轴与信号测量表（〔工具测量〕）",
        "![分镜总览](storyboard_clean.jpg)",
        "",
        "| 镜号 | 时段 | 入镜转场 | 〔工具测量〕信号分类 | 景别/机位 | 〔工具测量〕口播台词 | 〔工具测量〕OCR画面文字 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in shots:
        cam = "/".join(x for x in (s.get("shot_size"), s.get("camera_support")) if x) or "-"
        spk = (s.get("spoken_text") or "-").replace("|", "\\|")
        ocr_txt = (" / ".join(s.get("on_screen_texts") or []) or "-").replace("|", "\\|")
        sig_col = f"{s.get('signal_production_label_zh', s['production_label_zh'])} ({s.get('signal_production_confidence', s['production_confidence']):.2f})"
        lines.append(
            f"| #{s['index']} | {s['start']:.2f}–{s['end']:.2f}s ({s['duration']:.2f}s) | {s['transition_in']} | {sig_col} | {cam} | {spk} | {ocr_txt} |"
        )

    lines.extend(_render_agent_review_section(asset_pack))
    return "\n".join(lines) + "\n"


def _embed_image_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    ext = "png" if path.suffix.lower() == ".png" else "jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{ext};base64,{b64}"


def render_deconstruct_html(
    asset_pack: dict[str, Any],
    *,
    storyboard_path: Path,
    audio_chart_path: Path,
) -> str:
    """Render interactive HTML report visually separating Tool Measured vs Agent Judgment."""
    prov = asset_pack.get("provenance") or {}
    ingest = asset_pack.get("ingest") or {}
    audio = asset_pack.get("audio_profile") or {}
    pacing = asset_pack.get("pacing_profile") or {}
    hook = asset_pack.get("hook_forensics") or {}
    copy = asset_pack.get("copywriting_pack") or {}
    pkg = asset_pack.get("packaging_pack") or {}
    shots = asset_pack.get("shots") or []
    meth = asset_pack.get("reusable_methodology") or {}
    runtime_profile = asset_pack.get("runtime_profile") or {}

    sb_uri = _embed_image_data_uri(storyboard_path)
    au_uri = _embed_image_data_uri(audio_chart_path)

    shot_rows_html: list[str] = []
    for s in shots:
        is_hook = "1" if float(s["start"]) < 3.0 else "0"
        row_cls = "hook-row" if is_hook == "1" else ""
        cam = "/".join(x for x in (s.get("shot_size"), s.get("camera_support")) if x) or "-"
        ocr_vis = html.escape(" / ".join(s.get("on_screen_texts") or []) or "-")
        spk = html.escape(s.get("spoken_text") or "-")
        sig_lbl = html.escape(str(s.get("signal_production_label_zh") or s["production_label_zh"]))
        sig_conf = float(s.get("signal_production_confidence") or s["production_confidence"])
        agent_col = (
            f'<span class="badge-agent">Agent判断</span> {html.escape(s["production_label_zh"])}'
            if s.get("production_source") == "review"
            else "-"
        )
        agent_note = html.escape(str(s.get("visual_summary") or s.get("narrative_function_tag") or "-"))
        shot_rows_html.append(
            f'<tr class="{row_cls}" data-route="{html.escape(s["production_label"])}" data-hook="{is_hook}">'
            f'<td>#{s["index"]}</td>'
            f'<td>{s["start"]:.2f}–{s["end"]:.2f}s<br><small>{s["duration"]:.2f}s / {html.escape(s["transition_in"])}</small></td>'
            f'<td><span class="badge-tool">工具测量</span> {sig_lbl} ({sig_conf:.2f})</td>'
            f'<td>{agent_col}<br><small>{agent_note}</small></td>'
            f'<td>{html.escape(cam)}</td>'
            f'<td>{spk}</td>'
            f'<td>{ocr_vis}</td>'
            f"</tr>"
        )

    runtime_rows_html = ""
    if runtime_profile.get("stages"):
        r_rows = "".join(
            f"<tr><td>{html.escape(str(st['stage']))}</td><td>{st['elapsed_seconds']}s</td>"
            f"<td>{html.escape(str(st['device']))}</td><td>{st.get('peak_vram_mb') or '-'}</td>"
            f"<td>{html.escape(str(st['status']))}</td><td>{html.escape(str(st.get('note') or '-'))}</td></tr>"
            for st in runtime_profile["stages"]
        )
        runtime_rows_html = (
            '<div class="panel"><h2><span class="badge-tool">工具测量</span> 运行耗时与显存监控</h2>'
            f'<table><thead><tr><th>步骤</th><th>耗时</th><th>设备</th><th>显存峰值(MiB)</th><th>状态</th><th>说明</th></tr></thead><tbody>{r_rows}</tbody></table></div>'
        )

    agent_html_panel = '<div class="panel agent-panel"><h2><span class="badge-agent">Agent 判断</span> 复核状态</h2><p>尚未应用 review_pack.json 人工复核；当前页全部数据均来自工具测量。</p></div>'
    if prov.get("has_agent_review"):
        items_html: list[str] = []
        if pacing.get("reviewed_production_mix"):
            items_html.append(f"<p><strong>制作构成人工修正：</strong>{html.escape(_format_mix_line(pacing['reviewed_production_mix']))}</p>")
        if hook.get("agent_formula") or hook.get("agent_diagnosis"):
            items_html.append(f"<p><strong>Hook 定性归类：</strong><code>{html.escape(str(hook.get('agent_formula') or '-'))}</code> — {html.escape(str(hook.get('agent_diagnosis') or ''))} <small>(单视频不显示孤立总分；跨片对比见 hook-compare)</small></p>")
        if meth.get("core_structure_summary"):
            items_html.append(f"<p><strong>结构公式：</strong>{html.escape(str(meth['core_structure_summary']))}</p>")
        if meth.get("sound_design_recipe"):
            items_html.append(f"<p><strong>声音思路：</strong>{html.escape(str(meth['sound_design_recipe']))}</p>")
        agent_html_panel = f'<div class="panel agent-panel"><h2><span class="badge-agent">Agent 判断</span> 复核结论（与工具测量严格隔离）</h2>{"".join(items_html)}</div>'

    transcript_html = html.escape(copy.get("full_transcript") or "（纯音乐/无口播对白）")
    bpm_txt = f"{audio['tempo_bpm']:.1f} BPM" if audio.get("tempo_bpm") else "无固定拍"
    speech_ocr_txt = (
        f"{copy.get('chars_per_minute', 0):.0f} 字/分 · OCR {pkg.get('clean_count', 0)} 条"
        if copy.get("has_speech")
        else f"无口播 · OCR {pkg.get('clean_count', 0)} 条"
    )

    unreviewed_banner_html = (
        ""
        if prov.get("has_agent_review")
        else '<div class="panel" style="border-color:var(--warn)"><span class="badge-agent">未复核提醒</span> 当前画面制作类型（如代码/模板渲染、AI 生成）仅为像素信号自动猜测，未复核，常把真人出镜误判，仅供参考。</div>'
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Video-REA-Studio 拆解报告</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --warn:#f59e0b; --border:#334155; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:"Microsoft YaHei",system-ui,sans-serif; line-height:1.55; }}
  .wrap {{ max-width:1320px; margin:0 auto; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin:16px 0 24px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .card .k {{ color:var(--muted); font-size:12px; }}
  .card .v {{ font-size:19px; font-weight:700; margin-top:4px; color:var(--accent); }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:20px; }}
  .agent-panel {{ border-color:var(--warn); background:#1c1917; }}
  .badge-tool {{ display:inline-block; background:#0c4a6e; color:#7dd3fc; border-radius:4px; padding:1px 6px; font-size:11px; margin-right:6px; }}
  .badge-agent {{ display:inline-block; background:#78350f; color:#fcd34d; border-radius:4px; padding:1px 6px; font-size:11px; margin-right:6px; }}
  img {{ max-width:100%; border-radius:8px; border:1px solid var(--border); }}
  pre {{ background:#0b1120; padding:14px; border-radius:8px; white-space:pre-wrap; font-size:14px; border:1px solid var(--border); }}
  .filters {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px; }}
  .btn {{ background:#0b1120; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 12px; cursor:pointer; }}
  .btn.active {{ background:var(--accent); color:#0f172a; font-weight:700; border-color:var(--accent); }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:10px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }}
  th {{ color:var(--muted); background:#0b1120; }}
  tr.hook-row {{ background:rgba(245,158,11,0.08); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Video-REA-Studio 参考视频逆向拆解报告</h1>
  <p style="color:var(--muted)">源文件：{html.escape(str(ingest.get("original_source")))} | 工作尺寸：{ingest.get("work_width")}×{ingest.get("work_height")}</p>
  <div class="cards">
    <div class="card"><div class="k"><span class="badge-tool">工具测量</span> 总时长 / 镜数</div><div class="v">{pacing.get("total_duration")}s / {pacing.get("shot_count")} 镜</div></div>
    <div class="card"><div class="k"><span class="badge-tool">工具测量</span> 剪辑密度 / 均镜</div><div class="v">{pacing.get("cuts_per_minute")} 刀/分 · {pacing.get("avg_shot_s")}s</div></div>
    <div class="card"><div class="k"><span class="badge-tool">工具测量</span> 音乐节拍</div><div class="v">{html.escape(bpm_txt)}</div></div>
    <div class="card"><div class="k"><span class="badge-tool">工具测量</span> 口播与 OCR</div><div class="v">{html.escape(speech_ocr_txt)}</div></div>
  </div>
  {unreviewed_banner_html}
  {runtime_rows_html}
  <div class="panel"><h2><span class="badge-tool">工具测量</span> 音画时间轴与能量分布</h2><p style="color:var(--muted)">切点踩节拍 {_pct(audio.get("cuts_on_beat_ratio"))}（对齐 BGM 固定拍子网格） | 切点踩强音/起音 {_pct(audio.get("cuts_on_onset_ratio"))}（对齐口播重音/音效等瞬态起音；若远高于踩节拍，说明以口播与音效驱动切镜）。</p><img src="{au_uri}" alt="audio_clean"></div>
  <div class="panel"><h2><span class="badge-tool">工具测量</span> 纯净口播逐字稿（faster-whisper）</h2><p style="color:var(--muted)">{html.escape(str(audio.get("voice_truth_note") or ""))} ｜ 提示：长视频有同音错字，引用前要核对。</p><pre>{transcript_html}</pre></div>
  <div class="panel"><h2><span class="badge-tool">工具测量</span> 分镜联系表</h2><img src="{sb_uri}" alt="storyboard_clean"></div>
  <div class="panel">
    <h2>逐镜明细表（工具信号 vs Agent 复核并列标注）</h2>
    <div class="filters">
      <button class="btn active" onclick="filterShots('all', this)">全部镜头 ({len(shots)})</button>
      <button class="btn" onclick="filterShots('hook', this)">开头 Hook (0–3s)</button>
      <button class="btn" onclick="filterShots('code_render', this)">代码/模板</button>
      <button class="btn" onclick="filterShots('live_action', this)">实拍</button>
      <button class="btn" onclick="filterShots('screen_capture', this)">录屏/截图</button>
      <button class="btn" onclick="filterShots('ai_video', this)">AI生成</button>
    </div>
    <table><thead><tr><th>镜号</th><th>时段/转场</th><th>信号分类（工具测量）</th><th>Agent 复核列</th><th>景别/机位</th><th>口播台词</th><th>OCR 画面文字</th></tr></thead>
    <tbody>{''.join(shot_rows_html)}</tbody></table>
  </div>
  {agent_html_panel}
</div>
<script>
function filterShots(mode, btn) {{
  document.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('tbody tr').forEach(tr => {{
    if (mode === 'all') tr.style.display = '';
    else if (mode === 'hook') tr.style.display = tr.dataset.hook === '1' ? '' : 'none';
    else tr.style.display = tr.dataset.route === mode ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""


def write_studio_outputs(
    out_dir: Path,
    asset_pack: dict[str, Any],
    *,
    storyboard_path: Path,
    audio_chart_path: Path,
    review_pack: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Persist asset_pack.json, markdown/HTML reports, enhanced VIDEO.md, and review_pack.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_path = out_dir / "asset_pack.json"
    asset_path.write_text(json.dumps(asset_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_text = render_deconstruct_markdown(asset_pack)
    md_path = out_dir / "deconstruct_report.md"
    md_path.write_text(md_text, encoding="utf-8")

    html_text = render_deconstruct_html(
        asset_pack,
        storyboard_path=storyboard_path,
        audio_chart_path=audio_chart_path,
    )
    html_path = out_dir / "deconstruct_report.html"
    html_path.write_text(html_text, encoding="utf-8")

    pacing = asset_pack.get("pacing_profile") or {}
    audio = asset_pack.get("audio_profile") or {}
    hook = asset_pack.get("hook_forensics") or {}
    prov = asset_pack.get("provenance") or {}
    videomd_lines = [
        "---",
        "studio: video-rea-studio.v1",
        f"review_applied: {str(bool(prov.get('has_agent_review'))).lower()}",
        f"duration: {pacing.get('total_duration')}",
        f"shots: {pacing.get('shot_count')}",
        f"tempo_bpm: {audio.get('tempo_bpm')}",
        f"voice_present: {str(bool(audio.get('voice_present'))).lower()}",
        f"hook_formula_rule: {hook.get('candidate_formula')}",
        f"hook_formula_agent: {hook.get('agent_formula')}",
        "---",
        "",
        "# Stage-1 Reference Asset Index",
        "",
        "- Structured JSON asset pack: `asset_pack.json`",
        "- Human report (Markdown / HTML): `deconstruct_report.md` | `deconstruct_report.html`",
        "- Visual charts (CJK clean): `storyboard_clean.jpg` | `audio_clean.png`",
        "- Pure spoken ASR files: `speech/transcript.txt` | `speech/subtitles.srt` | `speech/segments.jsonl`",
        "- Raw signal forensics & SFX slices: `rea/VIDEO.md` | `rea/sfx/`",
        "- Pending/completed visual & hook review: `review_pack.json`",
        "",
    ]
    videomd_path = out_dir / "VIDEO.md"
    videomd_path.write_text("\n".join(videomd_lines), encoding="utf-8")

    out_files = {
        "asset_pack": asset_path,
        "report_md": md_path,
        "report_html": html_path,
        "video_md": videomd_path,
        "storyboard": storyboard_path,
        "audio_chart": audio_chart_path,
    }
    if review_pack is not None:
        rev_path = out_dir / "review_pack.json"
        rev_path.write_text(json.dumps(review_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        out_files["review_pack"] = rev_path

    return out_files
