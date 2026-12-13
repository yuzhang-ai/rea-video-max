"""Core cross-signal fusion engine: ASR hallucination guard, Hook forensics, pacing, and narrative skeleton."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

from video_rea_studio.asr_runner import AsrResult, align_asr_to_shots
from video_rea_studio.ingest import IngestResult
from video_rea_studio.rea_runner import ReaRunResult

# Weights from NoDeskAI/video-break-agentkit hook_analyzer_agent (sum = 1.0)
HOOK_RUBRIC_DIMENSIONS: tuple[dict[str, Any], ...] = (
    {
        "key": "visual_impact",
        "name_zh": "视觉冲击力",
        "weight": 0.30,
        "criteria": "前3秒画面对比度、主体清晰度、首帧定格/切镜张力或罕见视觉场景",
    },
    {
        "key": "verbal_hook",
        "name_zh": "语言钩子",
        "weight": 0.25,
        "criteria": "首句提问、反常识断言、权威背书叠加、紧迫感或强悬念留口",
    },
    {
        "key": "emotional_arousal",
        "name_zh": "情绪唤起",
        "weight": 0.15,
        "criteria": "好奇、共鸣、紧迫、惊奇或焦虑缓解等情绪唤醒强度",
    },
    {
        "key": "info_density",
        "name_zh": "信息密度",
        "weight": 0.15,
        "criteria": "前3-5秒有效关键词、专有名词、视觉信息层数与无废话程度",
    },
    {
        "key": "pacing_control",
        "name_zh": "节奏掌控",
        "weight": 0.15,
        "criteria": "首镜切点卡音、气口紧凑度、音效入点与BGM引入时机",
    },
)

# 8 proven hook archetypes from lindaro169/ugc-deconstructor
HOOK_FORMULAS: tuple[dict[str, str], ...] = (
    {"id": "authority_stack", "name_zh": "权威背书连击", "pattern": "连续抛出一线机构/大厂/高频热词证明重要性，再引出核心概念"},
    {"id": "curiosity_gap", "name_zh": "信息差/悬念留口", "pattern": "指出大众熟悉但说不清本质的对象，逼出‘到底是什么’的追问"},
    {"id": "problem_agitate_solve", "name_zh": "痛点放大-破局", "pattern": "直击具体踩坑场景并放大代价，随即给出解法方向"},
    {"id": "bold_claim", "name_zh": "反常识强断言", "pattern": "先下反直觉结论打破旧认知，再用实证拆解"},
    {"id": "visual_showcase", "name_zh": "高能视觉直出/结果前置", "pattern": "不废话直接展示震撼结果/丝滑工作流/前后对比，靠画面留人"},
    {"id": "direct_callout", "name_zh": "精准人群点名", "pattern": "前2秒点名身份或具体任务，筛选精准受众"},
    {"id": "micro_story", "name_zh": "微故事切入", "pattern": "以真实时间线或个人实测冲突开场"},
    {"id": "myth_bust", "name_zh": "辟谣/祛魅对比", "pattern": "对照流行误区与真实底层机制"},
)

# 19 standardized narrative functional tags from NoDeskAI/video-break-agentkit
NARRATIVE_FUNCTION_TAGS: tuple[str, ...] = (
    "强视觉钩子",
    "悬念/提问开篇",
    "痛点/现状引发共鸣",
    "个人经验背书",
    "权威/热点背书",
    "核心观点直接抛出",
    "核心干货展开",
    "概念定义拆解",
    "实操演示/方法步骤",
    "效果证明/前后对比",
    "典型误区纠偏",
    "视觉氛围烘托",
    "高频信息枚举/快剪",
    "过渡转折",
    "核心价值升华",
    "金句总结",
    "互动引导（赞藏评）",
    "行动号召（关注/进群）",
    "品牌/栏目定帧收尾",
)

PRODUCTION_LABEL_ZH: dict[str, str] = {
    "live_action": "实拍",
    "ai_video": "AI 生成视频",
    "avatar": "数字人/口播形象",
    "cg_3d": "3D 渲染",
    "code_render": "代码/模板渲染",
    "screen_capture": "屏幕录制/截图",
    "still_motion": "静态图动效",
    "static_hold": "定格静态画面",
    "anim_2d": "2D 动画",
    "stop_motion": "定格动画",
    "film_footage": "影视/新闻素材",
}


def compute_weighted_hook_score(scores: dict[str, float | int | None]) -> float | None:
    """Compute weighted 0-100 composite score from the 5 Hook rubric dimensions."""
    total_w = 0.0
    weighted_sum = 0.0
    for dim in HOOK_RUBRIC_DIMENSIONS:
        raw = scores.get(dim["key"])
        if isinstance(raw, (int, float)):
            val = max(0.0, min(100.0, float(raw)))
            w = float(dim["weight"])
            weighted_sum += val * w
            total_w += w
    if total_w <= 0.0:
        return None
    return round(weighted_sum / total_w, 1)


def reconcile_audio_truth(
    breakdown: dict[str, Any],
    asr: AsrResult,
) -> dict[str, Any]:
    """Resolve conflicts between rea-video acoustic heuristics and verified Whisper ASR."""
    audio = breakdown.get("audio") or {}
    voice = audio.get("voice") or {}
    music = audio.get("music") or {}
    sfx = audio.get("sfx") or {}

    rea_voice_present = bool(voice.get("present"))
    rea_voice_style = str(voice.get("style") or ("speech" if rea_voice_present else "none"))
    asr_has_speech = bool(asr.has_speech and asr.info.get("segment_count", 0) > 0)

    suppressed_fp = False
    voice_truth_note = ""
    if rea_voice_present and not asr_has_speech:
        suppressed_fp = True
        voice_present = False
        voice_style = "none"
        voice_truth_note = (
            "纠正声学误报：rea-video 基于基频谐波将片段判为"
            f"「{rea_voice_style} (F0={voice.get('f0_median_hz')}Hz)」，"
            "但本地 Whisper large-v3-turbo 检测有效语音为 0 段，判定为纯配乐/器乐泛音干扰。"
        )
    elif asr_has_speech:
        voice_present = True
        voice_style = "speech"
        if not rea_voice_present:
            voice_truth_note = "Whisper ASR 检出清晰口播，已补正声学层缺失标签。"
        else:
            voice_truth_note = (
                f"声学层与 Whisper ASR 一致确认存在口播（{asr.info.get('segment_count', 0)} 段，"
                f"净语速 {asr.info.get('chars_per_minute', 0)} 字/分）。"
            )
    else:
        voice_present = False
        voice_style = "none"
        voice_truth_note = "纯音乐/无口播画面，适合重点拆解视觉节奏与 BGM 卡点。"

    sfx_events = list(sfx.get("events") or [])
    synced_sfx = [ev for ev in sfx_events if ev.get("sync_with_visual")]
    tonic = music.get("key", {}).get("tonic")
    mode = music.get("key", {}).get("mode")
    musical_key = f"{tonic} {mode}".strip() if tonic else None

    return {
        "has_audio": bool(audio.get("has_audio", True)),
        "duration": round(float(audio.get("duration") or breakdown.get("source", {}).get("duration") or 0.0), 3),
        "rms_dbfs": audio.get("rms_dbfs"),
        "peak_dbfs": audio.get("peak_dbfs"),
        "silence_ratio": audio.get("silence_ratio"),
        "voice_present": voice_present,
        "voice_style": voice_style,
        "voice_suppressed_false_positive": suppressed_fp,
        "voice_truth_note": voice_truth_note,
        "rea_raw_voice": voice,
        "music_present": bool(music.get("present")),
        "music_ratio": music.get("ratio"),
        "tempo_bpm": music.get("tempo_bpm"),
        "beat_strength": music.get("beat_strength"),
        "musical_key": musical_key,
        "music_start": music.get("start"),
        "music_end": music.get("end"),
        "music_segments": list(music.get("segments") or []),
        "music_section_changes": list(music.get("section_changes") or []),
        "beats": list(music.get("beats") or []),
        "cuts_on_beat_ratio": audio.get("cuts_on_beat_ratio"),
        "cuts_on_onset_ratio": audio.get("cuts_on_onset_ratio"),
        "beat_synced_edit": bool(audio.get("beat_synced_edit")),
        "sfx_count": len(sfx_events),
        "sfx_synced_count": len(synced_sfx),
        "sfx_types_zh": dict(sfx.get("types_zh") or {}),
        "sfx_events": sfx_events,
        "energy_curve": list(audio.get("energy_curve") or []),
    }


def is_douyin_ui_sidebar_cue(bbox: Any, text: str = "") -> bool:
    """Detect OCR debris coming from Douyin's right-hand interaction bar (avatar/heart/likes/share)."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return False
    try:
        x0 = float(bbox[0])
        y0 = float(bbox[1])
    except (TypeError, ValueError):
        return False
    # Right interaction sidebar on mobile portrait / cropped phone recordings.
    if x0 >= 0.85 and y0 >= 0.35:
        return True
    if x0 >= 0.90 and y0 >= 0.18:
        return True
    return bool(x0 >= 0.82 and y0 >= 0.65 and re.fullmatch(r"\d+(?:\.\d+)?[wWkK万]?", text.strip()))


def _scrub_filtered_tokens_from_summary(summary_lines: list[str], filtered_texts: set[str]) -> list[str]:
    if not filtered_texts or not summary_lines:
        return summary_lines
    out: list[str] = []
    for line in summary_lines:
        cur = line
        for tok in sorted(filtered_texts, key=len, reverse=True):
            if not tok:
                continue
            cur = cur.replace(f"「{tok}」、", "").replace(f"、「{tok}」", "").replace(f"「{tok}」", "")
        out.append(cur)
    return out


def clean_packaging_cues(
    breakdown: dict[str, Any],
    *,
    filter_mobile_ui: bool = False,
) -> dict[str, Any]:
    """Deduplicate and separate on-screen OCR text cues from spoken copywriting."""
    pkg = breakdown.get("packaging") or {}
    raw_cues = list(pkg.get("text_cues") or [])
    cleaned: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, float]] = set()
    noise_filtered = 0
    ui_filtered = 0
    ui_filtered_texts: set[str] = set()

    for cue in raw_cues:
        text = str(cue.get("text") or "").strip()
        conf = float(cue.get("conf") or 0.0)
        t0 = round(float(cue.get("t0") or 0.0), 2)
        t1 = round(float(cue.get("t1") or t0), 2)
        bbox = cue.get("bbox_median") or cue.get("bbox")
        if not text:
            continue
        if filter_mobile_ui and is_douyin_ui_sidebar_cue(bbox, text):
            ui_filtered += 1
            for piece in text.split("/"):
                p = piece.strip()
                if p:
                    ui_filtered_texts.add(p)
            ui_filtered_texts.add(text)
            continue
        # Reject glaring single-character gibberish / ultra-low-confidence UI debris
        alnum = re.findall(r"[\w\u4e00-\u9fff]+", text)
        if conf < 0.55 and not alnum:
            noise_filtered += 1
            continue
        if len(text) == 1 and ord(text) < 128 and not text.isdigit():
            noise_filtered += 1
            continue

        dedup_key = (text.lower(), round(t0, 1))
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        style = cue.get("style_overlay") or cue.get("style") or {}
        cleaned.append(
            {
                "id": cue.get("id"),
                "t0": t0,
                "t1": t1,
                "shot": cue.get("shot"),
                "kind": cue.get("kind"),
                "kind_zh": cue.get("kind_zh") or "文字元素",
                "text": text,
                "conf": round(conf, 3),
                "band": cue.get("band"),
                "decor": list(cue.get("decor") or []),
                "fill": style.get("fill") or style.get("fill_name"),
                "style_zh": cue.get("style_zh"),
                "anim_out": (cue.get("anim_out") or {}).get("kind_zh"),
                "bbox": bbox,
            }
        )

    cleaned.sort(key=lambda c: (c["t0"], c["t1"]))
    by_kind: dict[str, int] = {}
    for item in cleaned:
        k = str(item["kind_zh"])
        by_kind[k] = by_kind.get(k, 0) + 1

    raw_summary = list((breakdown.get("summary") or {}).get("packaging") or [])
    summary_lines = _scrub_filtered_tokens_from_summary(raw_summary, ui_filtered_texts)

    return {
        "ocr_ran": bool(cleaned) or bool(raw_cues),
        "raw_count": len(raw_cues),
        "clean_count": len(cleaned),
        "noise_filtered_count": noise_filtered,
        "ui_filtered_count": ui_filtered,
        "ui_filtered_texts": sorted(ui_filtered_texts),
        "counts_by_kind_zh": by_kind,
        "text_cues": cleaned,
        "summary_lines": summary_lines,
    }


def _extract_shot_production(shot: dict[str, Any]) -> tuple[str, str, float, str, str, str, float]:
    """Read both raw signal production label and optional Agent review label without conflating them."""
    review = shot.get("review") or {}
    rev_probs = review.get("label_probs") or {}
    base = shot.get("base") or {}
    det_probs = (shot.get("deterministic") or {}).get("probs") or {}

    # Prefer uncontaminated deterministic pixel probs so apply-review never mutates tool-measured signal mix.
    if det_probs:
        sig_label = max(det_probs.items(), key=lambda kv: float(kv[1]))[0]
        sig_conf = round(float(det_probs[sig_label]), 3)
        sig_label_zh = PRODUCTION_LABEL_ZH.get(sig_label, sig_label)
    else:
        sig_label = str(base.get("label") or "unknown")
        sig_conf = round(float(base.get("confidence") or 0.0), 3)
        sig_label_zh = str(base.get("label_zh") or PRODUCTION_LABEL_ZH.get(sig_label, str(shot.get("verdict") or sig_label)))

    if rev_probs:
        top_label = max(rev_probs.items(), key=lambda kv: float(kv[1]))[0]
        rev_conf = round(float(rev_probs[top_label]), 3)
        rev_label_zh = PRODUCTION_LABEL_ZH.get(top_label, str(shot.get("verdict") or top_label))
        return top_label, rev_label_zh, rev_conf, "review", sig_label, sig_label_zh, sig_conf

    return sig_label, sig_label_zh, sig_conf, "signal", sig_label, sig_label_zh, sig_conf


def enrich_shots(
    breakdown: dict[str, Any],
    shot_speech: dict[str, dict[str, Any]],
    audio_truth: dict[str, Any],
    *,
    excluded_ui_texts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build enriched, uniform per-shot records joining signal, ASR, SFX, and camera forensics."""
    raw_shots = list(breakdown.get("shots") or [])
    sfx_events = audio_truth.get("sfx_events") or []
    enriched: list[dict[str, Any]] = []

    for shot in raw_shots:
        sid = str(shot["id"])
        t0 = round(float(shot.get("start") or 0.0), 3)
        t1 = round(float(shot.get("end") or 0.0), 3)
        dur = round(float(shot.get("duration") or max(0.0, t1 - t0)), 3)

        trans_raw = shot.get("transition_in")
        if isinstance(trans_raw, dict):
            transition_in = str(trans_raw.get("type") or trans_raw.get("kind") or "cut")
        else:
            transition_in = str(trans_raw or "cut")

        label, label_zh, conf, prod_src, sig_lbl, sig_lbl_zh, sig_conf = _extract_shot_production(shot)
        speech_info = shot_speech.get(sid) or {}

        shot_sfx = [
            {
                "t": ev.get("t"),
                "type": ev.get("type"),
                "on": (ev.get("on") or {}).get("what"),
                "clip": ev.get("clip"),
            }
            for ev in sfx_events
            if t0 - 0.15 <= float(ev.get("t") or -1.0) <= t1 + 0.15
        ]

        aspects = shot.get("aspects") or {}
        framing = (aspects.get("framing") or {}).get("measured") or {}
        camera = (aspects.get("camera") or {}).get("measured") or {}
        lighting = (aspects.get("lighting") or {}).get("measured") or {}

        repl = shot.get("replication") or {}
        scene_desc = ((repl.get("spec") or {}).get("scene") or {}).get("picture")
        review_desc = (shot.get("review") or {}).get("description")
        nar = shot.get("narrative") or {}

        # Extract non-subtitle OCR snippets for this shot (excluding filtered mobile UI debris).
        tracks = (shot.get("text") or {}).get("tracks") or []
        excluded_lower = {x.lower() for x in (excluded_ui_texts or set())}
        on_screen_texts: list[str] = []
        for tr in tracks:
            if tr.get("kind") == "subtitle":
                continue
            for txt in tr.get("texts") or []:
                cleaned_txt = str(txt).strip()
                if cleaned_txt and cleaned_txt.lower() not in excluded_lower and cleaned_txt not in on_screen_texts:
                    on_screen_texts.append(cleaned_txt)

        assets = shot.get("assets") or {}
        enriched.append(
            {
                "id": sid,
                "index": int(shot.get("index") or (len(enriched) + 1)),
                "start": t0,
                "end": t1,
                "duration": dur,
                "transition_in": transition_in,
                "signal_production_label": sig_lbl,
                "signal_production_label_zh": sig_lbl_zh,
                "signal_production_confidence": sig_conf,
                "production_label": label,
                "production_label_zh": label_zh,
                "production_confidence": conf,
                "production_source": prod_src,
                "shot_size": framing.get("shot_size"),
                "camera_support": camera.get("support"),
                "camera_move": camera.get("move") or camera.get("motion"),
                "key_side": lighting.get("key_side"),
                "lighting_ratio": lighting.get("ratio"),
                "spoken_text": speech_info.get("spoken_text") or "",
                "spoken_chars": int(speech_info.get("spoken_chars") or 0),
                "spoken_wpm": float(speech_info.get("spoken_wpm") or 0.0),
                "on_screen_texts": on_screen_texts[:8],
                "sfx_hits": shot_sfx,
                "visual_summary": str(review_desc or ""),
                "visual_summary_source": "agent_review" if review_desc else ("signal" if scene_desc else "none"),
                "signal_scene_hint": str(scene_desc or ""),
                "narrative_role": nar.get("role"),
                "narrative_role_zh": nar.get("role_zh"),
                "narrative_point": nar.get("point"),
                "narrative_function_tag": nar.get("function_tag"),
                "assets": {
                    "first_frame": assets.get("first_frame"),
                    "last_frame": assets.get("last_frame"),
                    "sheet": assets.get("sheet"),
                    "strip": assets.get("strip"),
                },
            }
        )
    return enriched


def build_hook_forensics(
    enriched_shots: list[dict[str, Any]],
    audio_truth: dict[str, Any],
    asr: AsrResult,
    packaging: dict[str, Any],
    review_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute objective 0-3s / 0-15s Hook telemetry and merge optional Agent rubric scores."""
    shots_3s = [s for s in enriched_shots if float(s["start"]) < 3.0]
    shots_15s = [s for s in enriched_shots if float(s["start"]) < 15.0]
    cuts_in_3s = sum(1 for s in shots_3s if float(s["start"]) > 0.0)
    cuts_in_15s = sum(1 for s in shots_15s if float(s["start"]) > 0.0)

    first_spoken = ""
    first_spoken_t0: float | None = None
    first_15s_lines: list[str] = []
    for seg in asr.segments:
        s0 = float(seg.get("start") or 0.0)
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        if not first_spoken and s0 < 5.0:
            first_spoken = txt
            first_spoken_t0 = round(s0, 2)
        if s0 < 15.0:
            first_15s_lines.append(txt)

    hook_sfx = [
        ev for ev in (audio_truth.get("sfx_events") or []) if float(ev.get("t") or 99.0) <= 3.5
    ]
    hook_cues = [
        c["text"]
        for c in (packaging.get("text_cues") or [])
        if float(c.get("t0") or 99.0) <= 3.5
    ]

    music_start = audio_truth.get("music_start")
    bgm_entry = (
        "0.0s 起音乐直接进入"
        if isinstance(music_start, (int, float)) and music_start <= 0.8
        else (f"{music_start:.1f}s 处引入配乐" if isinstance(music_start, (int, float)) else "无明确配乐")
    )

    candidate_formula = "visual_showcase"
    joined_15s = " ".join(first_15s_lines)
    if asr.has_speech:
        if any(q in joined_15s for q in ("？", "?", "什么", "为什么", "怎么")):
            candidate_formula = "curiosity_gap"
        elif any(tok in first_spoken for tok in ("OpenAI", "Google", "Claude", "DeepSeek", "去年", "研究")):
            candidate_formula = "authority_stack"
        else:
            candidate_formula = "direct_callout"

    agent_hook = (review_state or {}).get("hook_review") or {}
    scores: dict[str, float | int | None] = {
        str(k): v for k, v in (agent_hook.get("scores") or {}).items() if isinstance(v, (int, float))
    }
    raw_composite = compute_weighted_hook_score(scores)
    has_agent_hook = bool(agent_hook.get("formula_id") or agent_hook.get("diagnosis") or scores)

    return {
        "window_3s": {
            "shot_count": len(shots_3s),
            "cut_count": cuts_in_3s,
            "avg_shot_s": round(sum(min(3.0, float(s["end"])) - float(s["start"]) for s in shots_3s) / max(1, len(shots_3s)), 2),
            "production_labels_signal": [s["signal_production_label_zh"] for s in shots_3s],
            "sfx_count_0_3_5s": len(hook_sfx),
            "on_screen_cues": hook_cues[:8],
        },
        "window_15s": {
            "shot_count": len(shots_15s),
            "cut_count": cuts_in_15s,
            "spoken_lines": first_15s_lines,
        },
        "first_spoken_line": first_spoken,
        "first_spoken_start_s": first_spoken_t0,
        "bgm_entry_note": bgm_entry,
        "candidate_formula": candidate_formula,
        "rubric_dimensions": list(HOOK_RUBRIC_DIMENSIONS),
        "agent_formula": agent_hook.get("formula_id"),
        "agent_scores": scores,
        # Do not expose an isolated single-video score in reports; reserved for >=3-video comparison panels.
        "weighted_hook_score": None,
        "panel_raw_composite": raw_composite,
        "single_video_score_suppressed": raw_composite is not None,
        "agent_diagnosis": agent_hook.get("diagnosis"),
        "needs_agent_review": not has_agent_hook,
    }


def compute_pacing_profile(
    enriched_shots: list[dict[str, Any]],
    duration: float,
    audio_truth: dict[str, Any],
) -> dict[str, Any]:
    """Compute shot length distribution, cut frequency, and visual-production breakdown."""
    durs = [float(s["duration"]) for s in enriched_shots]
    n_shots = len(durs)
    mean_dur = round(sum(durs) / n_shots, 2) if n_shots else 0.0
    sorted_durs = sorted(durs)
    median_dur = round(sorted_durs[n_shots // 2], 2) if n_shots else 0.0
    cuts_per_min = round(((max(0, n_shots - 1)) / (duration / 60.0)), 1) if duration > 0 else 0.0

    # Measured signal-only production mix (always tool measured).
    sig_acc: dict[str, float] = {}
    for s in enriched_shots:
        slbl = str(s.get("signal_production_label") or s["production_label"])
        sig_acc[slbl] = sig_acc.get(slbl, 0.0) + float(s["duration"])
    sig_total = max(0.01, sum(sig_acc.values()))
    signal_mix: list[dict[str, Any]] = [
        {
            "label": k,
            "label_zh": PRODUCTION_LABEL_ZH.get(k, k),
            "seconds": round(v, 2),
            "ratio": round(v / sig_total, 4),
            "source": "signal",
        }
        for k, v in sorted(sig_acc.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Effective / Agent-reviewed production mix (tracked separately when Agent review applied).
    has_review = any(s.get("production_source") == "review" for s in enriched_shots)
    mix_acc: dict[str, float] = {}
    for s in enriched_shots:
        lbl = str(s["production_label"])
        mix_acc[lbl] = mix_acc.get(lbl, 0.0) + float(s["duration"])
    total_dur = max(0.01, sum(mix_acc.values()))
    mix_list: list[dict[str, Any]] = [
        {
            "label": k,
            "label_zh": PRODUCTION_LABEL_ZH.get(k, k),
            "seconds": round(v, 2),
            "ratio": round(v / total_dur, 4),
            "source": "agent_review" if has_review else "signal",
        }
        for k, v in sorted(mix_acc.items(), key=lambda kv: kv[1], reverse=True)
    ]

    trans_counts: dict[str, int] = {}
    for s in enriched_shots:
        t = str(s["transition_in"])
        trans_counts[t] = trans_counts.get(t, 0) + 1

    return {
        "total_duration": round(duration, 2),
        "shot_count": n_shots,
        "cuts_per_minute": cuts_per_min,
        "avg_shot_s": mean_dur,
        "median_shot_s": median_dur,
        "min_shot_s": round(min(durs), 2) if durs else 0.0,
        "max_shot_s": round(max(durs), 2) if durs else 0.0,
        "signal_production_mix": signal_mix,
        "reviewed_production_mix": mix_list if has_review else None,
        "production_mix": mix_list,
        "transitions": trans_counts,
        "cuts_on_beat_ratio": audio_truth.get("cuts_on_beat_ratio"),
        "cuts_on_onset_ratio": audio_truth.get("cuts_on_onset_ratio"),
    }


def group_narrative_acts(
    enriched_shots: list[dict[str, Any]],
    duration: float,
    has_speech: bool,
    review_state: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Group consecutive shots into structural spans and attach optional Agent act summaries."""
    if not enriched_shots:
        return []

    act_summary_map: dict[str, dict[str, Any]] = {}
    for entry in (review_state or {}).get("act_summaries") or []:
        aid = str(entry.get("id") or "")
        if aid:
            act_summary_map[aid] = entry

    acts: list[dict[str, Any]] = []
    # Use 3s hook boundary + evenly segmented structural spans unless speech sentences define clear breaks.
    act_defs: list[tuple[str, str, float, float]] = [("act_01_hook", "开头钩子段 (0–3s)", 0.0, min(3.2, duration))]
    rem_start = min(3.2, duration)
    if duration > rem_start + 1.0:
        span = duration - rem_start
        if span <= 15.0:
            act_defs.append(("act_02_body", "核心拆解段", rem_start, rem_start + span * 0.72))
            act_defs.append(("act_03_close", "收束/行动号召段", rem_start + span * 0.72, duration))
        else:
            step = span / 3.0
            act_defs.append(("act_02_setup", "铺垫与背景展开", rem_start, rem_start + step))
            act_defs.append(("act_03_core", "核心干货/机制演示", rem_start + step, rem_start + 2.0 * step))
            act_defs.append(("act_04_close", "成果收口/转化定帧", rem_start + 2.0 * step, duration))

    for act_id, title, a0, a1 in act_defs:
        members = [
            s
            for s in enriched_shots
            if (0.5 * (float(s["start"]) + float(s["end"])) >= a0 - 1e-6 and 0.5 * (float(s["start"]) + float(s["end"])) < a1 + (0.5 if a1 >= duration else 0.0))
        ]
        if not members:
            continue
        spoken = _join_cjk_aware(s["spoken_text"] for s in members if s["spoken_text"])
        modes = []
        for s in members:
            if s["production_label_zh"] not in modes:
                modes.append(s["production_label_zh"])
        tag_list = [s["narrative_function_tag"] for s in members if s.get("narrative_function_tag")]
        rev_act = act_summary_map.get(act_id) or {}
        acts.append(
            {
                "id": act_id,
                "title": title,
                "start": round(members[0]["start"], 2),
                "end": round(members[-1]["end"], 2),
                "duration": round(members[-1]["end"] - members[0]["start"], 2),
                "shot_ids": [m["id"] for m in members],
                "shot_count": len(members),
                "visual_modes_signal": list(dict.fromkeys(s["signal_production_label_zh"] for s in members)),
                "visual_modes": modes,
                "spoken_summary": spoken if has_speech else "",
                "function_tags": list(dict.fromkeys(tag_list)),
                "agent_summary": str(rev_act.get("summary") or "").strip(),
                "agent_role_tag": str(rev_act.get("function_tag") or "").strip(),
            }
        )
    return acts


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[._'-][A-Za-z0-9]+)*")


def count_spoken_units(text: str) -> int:
    """Count spoken units consistently: 1 per CJK character, 1 per English word or number."""
    cjk = len(_CJK_CHAR_RE.findall(text or ""))
    latin = len(_LATIN_WORD_RE.findall(text or ""))
    return cjk + latin


def build_copywriting_pack(asr: AsrResult) -> dict[str, Any]:
    """Assemble pure spoken copywriting pack free of OCR packaging noise."""
    full_text = asr.transcript_text.strip()
    punct_sentences = [s.strip() for s in re.split(r"(?<=[。！？!?\.])\s*", full_text) if s.strip()]
    seg_texts = [str(s.get("text") or "").strip() for s in asr.segments if str(s.get("text") or "").strip()]

    # Split Whisper segments at commas/sentence stops so merged multi-clause segments reflect real spoken lines.
    whisper_clauses: list[str] = []
    for st in seg_texts:
        for part in re.split(r"[。！？!?，,]+", st):
            p = part.strip()
            if p and count_spoken_units(p) > 0:
                whisper_clauses.append(p)

    punct_lens = [count_spoken_units(s) for s in punct_sentences if count_spoken_units(s) > 0]
    punct_avg = (sum(punct_lens) / len(punct_lens)) if punct_lens else 0.0

    # Fall back to Whisper pause/comma clauses when ASR output has sparse sentence-ending punctuation.
    if whisper_clauses and (
        not punct_sentences
        or punct_avg > 28.0
        or len(punct_sentences) < max(2, len(whisper_clauses) // 2)
    ):
        units = whisper_clauses
        unit_basis = "whisper_segments"
    else:
        units = punct_sentences
        unit_basis = "punctuation"

    unit_lens = [count_spoken_units(u) for u in units if count_spoken_units(u) > 0]
    avg_sentence_chars = round(sum(unit_lens) / len(unit_lens), 1) if unit_lens else 0.0
    median_sentence_chars = round(float(statistics.median(unit_lens)), 1) if unit_lens else 0.0

    # Extract notable proper-noun/English technical terms or quoted anchors.
    latin_terms = list(dict.fromkeys(re.findall(r"[A-Za-z][A-Za-z0-9._-]{1,24}", full_text)))
    return {
        "has_speech": asr.has_speech,
        "detected_language": asr.info.get("detected_language", "none"),
        "full_transcript": full_text,
        "segment_count": len(asr.segments),
        "char_count": int(asr.info.get("char_count") or len(full_text.replace(" ", ""))),
        "chars_per_minute": float(asr.info.get("chars_per_minute") or 0.0),
        "sentence_count": len(units),
        "sentence_unit_basis": unit_basis,
        "avg_sentence_chars": avg_sentence_chars,
        "median_sentence_chars": median_sentence_chars,
        "key_latin_terms": latin_terms[:20],
        "timestamped_lines": [
            {"start": s["start"], "end": s["end"], "text": s["text"]}
            for s in asr.segments
        ],
        "files": {
            "transcript": "speech/transcript.txt",
            "timestamped": "speech/transcript_timestamped.txt",
            "srt": "speech/subtitles.srt",
            "segments_jsonl": "speech/segments.jsonl",
            "asr_info": "speech/asr_info.json",
        },
    }


def merge_review_into_shots(
    enriched_shots: list[dict[str, Any]],
    review_state: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Overlay Agent-reviewed narrative tags, descriptions, and routes onto enriched shots."""
    if not review_state:
        return enriched_shots
    rev_map: dict[str, dict[str, Any]] = {}
    for item in review_state.get("shots") or []:
        sid = str(item.get("id") or "")
        ans = item.get("answer") if isinstance(item.get("answer"), dict) else item
        if sid and isinstance(ans, dict):
            rev_map[sid] = ans

    for s in enriched_shots:
        ans = rev_map.get(str(s["id"]))
        if not ans:
            continue
        if ans.get("narrative_function_tag"):
            s["narrative_function_tag"] = str(ans["narrative_function_tag"])
        if ans.get("narrative_point"):
            s["narrative_point"] = str(ans["narrative_point"])
        if ans.get("description"):
            s["visual_summary"] = str(ans["description"])
            s["visual_summary_source"] = "agent_review"
        probs = ans.get("label_probs")
        if isinstance(probs, dict) and probs:
            top_lbl = max(probs.items(), key=lambda kv: float(kv[1]))[0]
            s["production_label"] = top_lbl
            s["production_label_zh"] = PRODUCTION_LABEL_ZH.get(top_lbl, top_lbl)
            s["production_confidence"] = round(float(probs[top_lbl]), 3)
            s["production_source"] = "review"
    return enriched_shots


def detect_repetitive_shot_descriptions(
    shots: list[dict[str, Any]],
    *,
    max_ratio: float = 0.30,
    min_count: int = 4,
) -> list[str]:
    """Warn if Agent/shot descriptions repeat identical boilerplate across >30% of shots."""
    n = len(shots)
    if n < min_count:
        return []
    warnings: list[str] = []
    for field in ("visual_summary", "narrative_point"):
        counts: dict[str, int] = {}
        for s in shots:
            val = str(s.get(field) or "").strip()
            if val and val != "-":
                counts[val] = counts.get(val, 0) + 1
        for text, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
            ratio = cnt / float(n)
            if cnt >= min_count and ratio > max_ratio:
                preview = text[:32] + ("…" if len(text) > 32 else "")
                warnings.append(
                    f"检测到批量套用同句 {field}: 「{preview}」在 {cnt}/{n} 个镜头中完全重复 ({ratio:.0%} > 30%)，"
                    "建议改用段落级总结或只对真正看图核对的镜头写差异化描述。"
                )
    return warnings


def compare_hook_panel(entries: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Rank >=3 reference videos relatively on Hook metrics and optional Agent rubric scores."""
    if len(entries) < 3:
        raise ValueError(
            f"Hook 评分对比至少需要 3 条视频作为参照系，当前仅传入 {len(entries)} 条。"
        )
    rows: list[dict[str, Any]] = []
    for name, pack in entries:
        hook = pack.get("hook_forensics") or {}
        w3 = hook.get("window_3s") or {}
        scores = dict(hook.get("agent_scores") or {})
        raw_comp = hook.get("panel_raw_composite") or compute_weighted_hook_score(scores)
        rows.append(
            {
                "name": name,
                "shot_count_3s": int(w3.get("shot_count") or 0),
                "cut_count_3s": int(w3.get("cut_count") or 0),
                "avg_shot_s_3s": float(w3.get("avg_shot_s") or 0.0),
                "sfx_0_3_5s": int(w3.get("sfx_count_0_3_5s") or 0),
                "bgm_entry_note": str(hook.get("bgm_entry_note") or "-"),
                "first_spoken_line": str(hook.get("first_spoken_line") or "（无口播）"),
                "agent_formula": hook.get("agent_formula") or hook.get("candidate_formula"),
                "agent_scores": scores,
                "raw_composite": raw_comp,
            }
        )

    scored_vals = [float(r["raw_composite"]) for r in rows if r["raw_composite"] is not None]
    panel_mean = round(sum(scored_vals) / len(scored_vals), 1) if scored_vals else None
    for r in rows:
        rc = r["raw_composite"]
        r["delta_vs_panel_mean"] = round(float(rc) - panel_mean, 1) if (rc is not None and panel_mean is not None) else None

    rows.sort(
        key=lambda r: (
            -(float(r["raw_composite"]) if r["raw_composite"] is not None else -1.0),
            -r["cut_count_3s"],
        )
    )
    for rank_idx, r in enumerate(rows, start=1):
        r["panel_rank"] = rank_idx

    return {
        "panel_size": len(rows),
        "panel_mean_score": panel_mean,
        "rows": rows,
    }


def analyze_all(
    ingest: IngestResult,
    rea_run: ReaRunResult,
    breakdown: dict[str, Any],
    asr: AsrResult,
    review_state: dict[str, Any] | None = None,
    *,
    runtime_profile: dict[str, Any] | None = None,
    bgm_wav: str | None = None,
    stems_mode: str = "off",
) -> dict[str, Any]:
    """Synthesize ingest, rea-video breakdown, Whisper ASR, and review answers into unified asset pack."""
    audio_truth = reconcile_audio_truth(breakdown, asr)
    audio_truth["stems_mode"] = stems_mode
    if bgm_wav:
        audio_truth["bgm_wav"] = bgm_wav
    filter_ui = bool(ingest.cropped or ingest.is_screen_recording_ui or (ingest.work_height > ingest.work_width))
    packaging = clean_packaging_cues(breakdown, filter_mobile_ui=filter_ui)
    raw_shots = list(breakdown.get("shots") or [])
    shot_speech = align_asr_to_shots(asr.segments, raw_shots)
    enriched_shots = merge_review_into_shots(
        enrich_shots(
            breakdown,
            shot_speech,
            audio_truth,
            excluded_ui_texts=set(packaging.get("ui_filtered_texts") or []),
        ),
        review_state,
    )

    duration = float(audio_truth["duration"] or ingest.duration or 0.0)
    pacing = compute_pacing_profile(enriched_shots, duration, audio_truth)
    hook = build_hook_forensics(enriched_shots, audio_truth, asr, packaging, review_state=review_state)
    copywriting = build_copywriting_pack(asr)
    acts = group_narrative_acts(enriched_shots, duration, asr.has_speech, review_state=review_state)

    has_review = bool(
        review_state
        and (
            review_state.get("hook_review")
            or review_state.get("act_summaries")
            or review_state.get("reusable_methodology")
            or any(
                any(v is not None for v in (item.get("answer") or {}).values())
                for item in (review_state.get("shots") or [])
            )
        )
    )

    warnings = list(dict.fromkeys([*ingest.warnings, *rea_run.warnings, *asr.warnings]))
    if audio_truth["voice_suppressed_false_positive"]:
        warnings.append(audio_truth["voice_truth_note"])

    rea_summary = breakdown.get("summary") or {}
    return {
        "schema": "video-rea-studio.asset_pack.v1",
        "provenance": {
            "has_agent_review": has_review,
            "measurement_label": "工具测量",
            "agent_label": "Agent 判断",
        },
        "meta": {
            "original_source": ingest.original_source,
            "raw_video": str(ingest.raw_video_path),
            "working_video": str(ingest.working_video_path),
            "rea_dir": str(rea_run.rea_dir),
            "ocr_enabled": rea_run.ocr_enabled,
            "ocr_strategy": rea_run.ocr_strategy,
            "stems_mode": stems_mode,
            "rea_elapsed_seconds": rea_run.elapsed_seconds,
            "review_applied": has_review,
        },
        "ingest": ingest.to_dict(),
        "audio_profile": audio_truth,
        "pacing_profile": pacing,
        "hook_forensics": hook,
        "copywriting_pack": copywriting,
        "packaging_pack": packaging,
        "narrative_acts": acts,
        "shots": enriched_shots,
        "rea_summary_aspects": list(rea_summary.get("aspects") or []),
        "rea_confidence": rea_summary.get("confidence"),
        "reusable_methodology": (review_state or {}).get("reusable_methodology") or {},
        "runtime_profile": runtime_profile,
        "warnings": warnings,
    }


def extract_review_tasks(
    asset_pack: dict[str, Any],
    rea_review_tasks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create unified Agent review template covering visual classification, 5D Hook rubric, and narrative tags."""
    shots_out: list[dict[str, Any]] = []
    rea_tasks_by_id: dict[str, dict[str, Any]] = {}
    for t in (rea_review_tasks or {}).get("shots") or []:
        rea_tasks_by_id[str(t.get("id") or t.get("shot_id") or "")] = t

    for s in asset_pack.get("shots") or []:
        sid = str(s["id"])
        rea_t = rea_tasks_by_id.get(sid) or {}
        if s["production_confidence"] < 0.72 or rea_t or float(s["start"]) < 3.5:
            shots_out.append(
                {
                    "id": sid,
                    "start": s["start"],
                    "end": s["end"],
                    "sheet_image": f"rea/{s['assets'].get('sheet')}" if s.get("assets", {}).get("sheet") else None,
                    "first_frame": f"rea/{s['assets'].get('first_frame')}" if s.get("assets", {}).get("first_frame") else None,
                    "current_label": s["production_label"],
                    "current_confidence": s["production_confidence"],
                    "spoken_text": s["spoken_text"],
                    "reason": rea_t.get("reason") or ("开头3秒关键镜" if float(s["start"]) < 3.5 else "低置信度待看图核对"),
                    "answer": {
                        "image_source": None,
                        "label_probs": None,
                        "description": None,
                        "narrative_function_tag": None,
                        "narrative_point": None,
                    },
                }
            )

    return {
        "schema": "video-rea-studio.review_pack.v1",
        "instructions": (
            "看图（storyboard_clean.jpg 与 shots/*_first.jpg）后填写本文件，"
            "再用 `rea-studio apply-review <out_dir>` 写回最终资产包与报告。"
            "注意：不要向多镜批量复制粘贴相同描述；共性结构请写在 `act_summaries`，"
            "仅在镜头内容确有误判或有独立看点时再填 `shots[].answer.description`。"
        ),
        "available_hook_formulas": [f["id"] for f in HOOK_FORMULAS],
        "available_narrative_tags": list(NARRATIVE_FUNCTION_TAGS),
        "hook_review": {
            "formula_id": asset_pack.get("hook_forensics", {}).get("agent_formula"),
            "scores": {dim["key"]: None for dim in HOOK_RUBRIC_DIMENSIONS},
            "diagnosis": "",
        },
        "act_summaries": [
            {
                "id": act["id"],
                "title": act["title"],
                "start": act["start"],
                "end": act["end"],
                "function_tag": "",
                "summary": "",
            }
            for act in (asset_pack.get("narrative_acts") or [])
        ],
        "reusable_methodology": {
            "core_structure_summary": "",
            "why_it_retains": [],
            "sound_design_recipe": "",
            "visual_execution_recipe": "",
            "adaptable_hook_variants": [],
        },
        "shots": shots_out,
    }


def _join_cjk_aware(parts: Any) -> str:
    """Join spoken fragments without inserting artificial spaces between CJK glyphs."""
    out = ""
    for raw in parts:
        frag = str(raw).strip()
        if not frag:
            continue
        if not out:
            out = frag
        elif out[-1].isascii() and out[-1].isalnum() and frag[0].isascii() and frag[0].isalnum():
            out += " " + frag
        else:
            out += frag
    return out


def merge_energy_peak_t(audio_truth: dict[str, Any]) -> float | None:
    """Return timestamp (seconds) of the highest audio RMS energy point."""
    curve = audio_truth.get("energy_curve") or []
    best_t: float | None = None
    best_db = -math.inf
    for pt in curve:
        if isinstance(pt, dict):
            db = float(pt.get("db") or -120.0)
            if db > best_db:
                best_db = db
                best_t = float(pt.get("t") or 0.0)
        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
            db = float(pt[1])
            if db > best_db:
                best_db = db
                best_t = float(pt[0])
    return round(best_t, 2) if best_t is not None else None
