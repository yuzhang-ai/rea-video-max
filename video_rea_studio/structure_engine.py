"""v2.0 Structure Blueprint Engine: Opening Hook, Highlight Peaks, Re-hook Candidates,
Ending Forensics, Enriched Line Timeline Context, Methodology Fusion, and Stage-2 Constraints.

Strictly separates `source: "tool_measured"` deterministic metrics from `source: "agent_judgment"`
editorial annotations, and auto-links every judgment to scoped `evidence_ids`.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from video_rea_studio.analyzer import count_spoken_units
from video_rea_studio.performance_engine import build_performance_timeline
from video_rea_studio.rhythm_engine import (
    _clean_chars,
    compute_human_feel_appendix,
    compute_segment_metrics,
    detect_boundary_candidates,
    extract_text_events,
    extract_visual_events,
    extract_word_timeline,
    format_mmss,
)
from video_rea_studio.v2_schema import SCHEMA_VERSION, make_interval, scoped_id

_QUESTION_RE = re.compile(r"[？?]|为什么|怎么|到底|是不是|有没有|吗[？?]?")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?:%|倍|万|亿|个|天|分钟|秒|块|元)?")
_CONTRAST_RE = re.compile(
    r"但是|不过|其实|反而|没想到|结果|却|不是|别再|千万别|反转|居然|竟然|翻车|坑"
)
_DIRECT_ADDRESS_RE = re.compile(r"你们|你|咱们|大家|各位")

_REHOOK_LEXICAL_RE = re.compile(
    r"(?:但是|不过|其实|反转|没想到|坑|为什么|？|\?|翻车|直接|\d+%|\d+倍|\d+万|\d+个)"
)
_REHOOK_QUESTION_RE = re.compile(r"(?:为什么|？|\?)")
_REHOOK_NUMBER_RE = re.compile(r"(?:\d+%|\d+倍|\d+万|\d+个)")
_REHOOK_CONTRAST_RE = re.compile(r"(?:但是|不过|其实|反转|没想到|坑|翻车|直接)")

_CTA_RE = re.compile(r"(?:关注|点赞|收藏|评论|下期|再见|拜拜|我是|主页|开源|链接)")


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _load_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _locate_snippet(text: str, max_chars: int = 24) -> str:
    """Return a compact定位 snippet (<=24 chars) without verbatim long-form copy."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 1)] + "…"


def _merge_intervals(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned = sorted((max(0.0, a), max(a, b)) for a, b in spans if b > a)
    if not cleaned:
        return []
    merged: list[tuple[float, float]] = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _dedup_ids(ids: Sequence[str | None]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in ids:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _normalize_prosody_lines(
    speech_segments: list[dict[str, Any]],
    prosody_data: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Build normalized timestamped speech lines with pauses and prosody metrics."""
    raw_lines = list((prosody_data or {}).get("lines") or [])
    if raw_lines:
        base_lines = [dict(r) for r in raw_lines if str(r.get("text") or "").strip()]
    else:
        base_lines = [
            {
                "start": float(_safe_float(s.get("start"), 0.0) or 0.0),
                "end": float(_safe_float(s.get("end"), _safe_float(s.get("start"), 0.0)) or 0.0),
                "text": str(s.get("text") or "").strip(),
                "prosody": {},
            }
            for s in speech_segments
            if str(s.get("text") or "").strip()
        ]

    base_lines.sort(key=lambda r: (float(_safe_float(r.get("start"), 0.0) or 0.0), float(_safe_float(r.get("end"), 0.0) or 0.0)))
    out: list[dict[str, Any]] = []
    prev_end: float | None = None
    for row in base_lines:
        s0 = max(0.0, float(_safe_float(row.get("start"), 0.0) or 0.0))
        s1 = max(s0, float(_safe_float(row.get("end"), s0) or s0))
        txt = str(row.get("text") or "").strip()
        p = dict(row.get("prosody") or {}) if isinstance(row.get("prosody"), dict) else {}
        chars = count_spoken_units(txt)
        if p.get("rate") is None and chars > 0:
            p["rate"] = round(chars / max(0.1, s1 - s0), 2)
        pb = _safe_float(row.get("pause_before_s"))
        if pb is None and prev_end is not None:
            pb = round(max(0.0, s0 - prev_end), 2)
        prev_end = max(prev_end, s1) if prev_end is not None else s1
        out.append(
            {
                "start": round(s0, 3),
                "end": round(s1, 3),
                "text": txt,
                "prosody": p,
                "pause_before_s": pb,
            }
        )
    return out


def _build_timeline_context(
    media_id: str,
    lines: list[dict[str, Any]],
    shot_performances: list[dict[str, Any]],
    text_events: list[dict[str, Any]],
    sfx_events: list[dict[str, Any]],
    music_segments: list[list[float]],
) -> list[dict[str, Any]]:
    """Build enriched line-by-line timeline context keyed by stable `line_id`."""
    all_motion_events: list[dict[str, Any]] = []
    for sp in shot_performances:
        all_motion_events.extend(sp.get("motion_events") or [])

    ctx: list[dict[str, Any]] = []
    for idx, row in enumerate(lines, start=1):
        line_id = scoped_id(media_id, "line", idx)
        s0 = float(row["start"])
        s1 = max(s0, float(row["end"]))
        q1 = max(s1, s0 + 0.05)
        txt = str(row["text"])
        chars = count_spoken_units(txt)
        p = row.get("prosody") or {}
        rate_cps = _safe_float(p.get("rate"))
        if rate_cps is None and chars > 0:
            rate_cps = round(chars / max(0.1, s1 - s0), 2)
        f0_hz = _safe_float(p.get("f0_hz"))
        range_st = _safe_float(p.get("range_st"))
        pause_before = _safe_float(row.get("pause_before_s"))

        overlapping_shots = [
            sp
            for sp in shot_performances
            if _overlap_len(
                s0,
                q1,
                float(sp["interval"]["start_s"]),
                max(float(sp["interval"]["end_s"]), float(sp["interval"]["start_s"]) + 0.01),
            )
            > 0.0
        ]
        shot_ids = [str(sp["shot_id"]) for sp in overlapping_shots]
        prod_labels = _dedup_ids([str(sp.get("production_label") or "") for sp in overlapping_shots])

        on_screen: list[str] = []
        seen_txt: set[str] = set()
        for ev in text_events:
            et0 = float(_safe_float(ev.get("t0"), 0.0) or 0.0)
            et1 = max(et0 + 0.05, float(_safe_float(ev.get("t1"), et0) or et0))
            if _overlap_len(s0, q1, et0, et1) > 0.0:
                snip = _locate_snippet(str(ev.get("text") or ""), 24)
                key = _clean_chars(snip).lower()
                if snip and key and key not in seen_txt:
                    seen_txt.add(key)
                    on_screen.append(snip)
                if len(on_screen) >= 4:
                    break

        sfx_tags: list[str] = []
        for sfx in sfx_events:
            st = float(_safe_float(sfx.get("t"), -1.0) or -1.0)
            if s0 - 0.15 <= st <= q1 + 0.15:
                tag = str(sfx.get("group") or sfx.get("type") or "sfx")
                if tag not in sfx_tags:
                    sfx_tags.append(tag)

        mot_count = sum(
            1
            for m in all_motion_events
            if _overlap_len(s0, q1, float(m["t0"]), max(float(m["t1"]), float(m["t0"]) + 0.05)) > 0.0
        )

        music_active = any(
            _overlap_len(s0, q1, float(ms[0]), float(ms[1])) > 0.0
            for ms in music_segments
            if len(ms) >= 2
        )

        ctx.append(
            {
                "line_id": line_id,
                "index": idx,
                "time_label": format_mmss(s0),
                "interval": make_interval(s0, s1),
                "text": txt,
                "char_count": chars,
                "rate_cps": round(rate_cps, 2) if rate_cps is not None else None,
                "pause_before_s": round(pause_before, 2) if pause_before is not None else None,
                "f0_hz": round(f0_hz, 1) if f0_hz is not None else None,
                "range_st": round(range_st, 1) if range_st is not None else None,
                "shot_ids": shot_ids,
                "production_labels": prod_labels,
                "on_screen_texts": on_screen,
                "sfx_groups": sfx_tags,
                "motion_event_count": mot_count,
                "music_active": music_active,
            }
        )
    return ctx


def _find_shot_at(shot_performances: list[dict[str, Any]], t: float) -> dict[str, Any] | None:
    for sp in shot_performances:
        s0 = float(sp["interval"]["start_s"])
        s1 = float(sp["interval"]["end_s"])
        if s0 <= t <= s1:
            return sp
    if not shot_performances:
        return None
    return min(shot_performances, key=lambda sp: abs(float(sp["interval"]["start_s"]) - t))


def _find_line_near(
    timeline_context: list[dict[str, Any]],
    t: float,
    max_dist_s: float = 2.0,
) -> dict[str, Any] | None:
    for row in timeline_context:
        iv = row["interval"]
        if float(iv["start_s"]) <= t <= float(iv["end_s"]):
            return row
    best: dict[str, Any] | None = None
    best_d = max_dist_s + 1e-9
    for row in timeline_context:
        iv = row["interval"]
        d = min(abs(t - float(iv["start_s"])), abs(t - float(iv["end_s"])))
        if d < best_d:
            best_d = d
            best = row
    return best


def _build_opening_hook(
    duration_s: float,
    shot_performances: list[dict[str, Any]],
    rhythm_tracks: dict[str, Any],
    timeline_context: list[dict[str, Any]],
    text_events: list[dict[str, Any]],
    existing_review_pack: dict[str, Any] | None,
) -> dict[str, Any]:
    w3 = min(3.0, duration_s)
    w15 = min(15.0, duration_s)
    w30 = min(30.0, duration_s)

    def _shots_in(end_t: float) -> list[dict[str, Any]]:
        return [
            sp
            for sp in shot_performances
            if _overlap_len(
                0.0,
                end_t,
                float(sp["interval"]["start_s"]),
                max(float(sp["interval"]["end_s"]), float(sp["interval"]["start_s"]) + 0.01),
            )
            > 0.0
        ]

    shots_3 = _shots_in(w3)
    shots_15 = _shots_in(w15)
    shots_30 = _shots_in(w30)
    cuts = [float(t) for t in (rhythm_tracks.get("cuts") or [])]

    def _weighted_cv(feature_name: str, end_t: float) -> float | None:
        num = 0.0
        den = 0.0
        for sp in shots_3 if end_t <= 3.01 else shots_15:
            val = (sp.get("camera_motion") or {}).get("cv_features", {}).get(feature_name)
            if val is None:
                continue
            ov = _overlap_len(0.0, end_t, float(sp["interval"]["start_s"]), float(sp["interval"]["end_s"]))
            if ov > 0.0:
                num += float(val) * ov
                den += ov
        return round(num / den, 4) if den > 0.0 else None

    all_motion_events = [m for sp in shot_performances for m in (sp.get("motion_events") or [])]
    mot_0_3 = [m for m in all_motion_events if float(m["t0"]) <= w3]
    mot_0_15 = [m for m in all_motion_events if float(m["t0"]) <= w15]

    opening_texts: list[dict[str, Any]] = []
    max_h_ratio: float | None = None
    text_cnt_0_3 = 0
    text_cnt_0_15 = 0
    for ev in text_events:
        t0 = float(_safe_float(ev.get("t0"), 0.0) or 0.0)
        t1 = max(t0, float(_safe_float(ev.get("t1"), t0) or t0))
        if t0 <= w3:
            text_cnt_0_3 += 1
        if t0 <= w15:
            text_cnt_0_15 += 1
            bbox = ev.get("bbox")
            h_ratio = (
                round(float(bbox[3]), 4)
                if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 and _safe_float(bbox[3]) is not None
                else None
            )
            if h_ratio is not None:
                max_h_ratio = h_ratio if max_h_ratio is None else max(max_h_ratio, h_ratio)
            if len(opening_texts) < 6:
                opening_texts.append(
                    {
                        "t0": round(t0, 2),
                        "t1": round(t1, 2),
                        "role": str(ev.get("kind_zh") or ev.get("kind") or "label"),
                        "height_ratio": h_ratio,
                        "snippet": _locate_snippet(str(ev.get("text") or ""), 24),
                    }
                )

    first_shot_info: dict[str, Any] | None = None
    if shot_performances:
        s0 = shot_performances[0]
        framing_res = ((s0.get("visual_craft") or {}).get("framing") or {}).get("result") or {}
        first_shot_info = {
            "shot_id": s0["shot_id"],
            "duration_s": s0["interval"]["duration_s"],
            "transition_in_type": s0["transition_in"]["type"],
            "production_label": s0["production_label"],
            "framing_shot_size": framing_res.get("shot_size"),
        }

    visual_track = {
        "source": "tool_measured",
        "shots_0_3s": len(shots_3),
        "shots_0_15s": len(shots_15),
        "shots_0_30s": len(shots_30),
        "cuts_0_3s": sum(1 for c in cuts if c <= w3),
        "cuts_0_15s": sum(1 for c in cuts if c <= w15),
        "cuts_0_30s": sum(1 for c in cuts if c <= w30),
        "avg_face_presence_0_3s": _weighted_cv("face_presence", w3),
        "avg_face_area_0_3s": _weighted_cv("face_area", w3),
        "avg_flow_median_0_3s": _weighted_cv("flow_median", w3),
        "motion_events_0_3s": len(mot_0_3),
        "motion_events_0_15s": len(mot_0_15),
        "opening_text_count_0_3s": text_cnt_0_3,
        "opening_text_count_0_15s": text_cnt_0_15,
        "max_text_height_ratio_0_15s": max_h_ratio,
        "opening_text_titles": opening_texts,
        "first_shot": first_shot_info,
    }

    # Audio track
    energy_curve = rhythm_tracks.get("audio_energy_curve") or []
    all_db = [float(pt[1]) for pt in energy_curve if len(pt) >= 2 and pt[1] is not None]
    db_0_3 = [
        float(pt[1])
        for pt in energy_curve
        if len(pt) >= 2 and pt[1] is not None and float(pt[0]) <= w3
    ]
    rms_0_3 = round(sum(db_0_3) / len(db_0_3), 1) if db_0_3 else None
    med_db = round(float(statistics.median(all_db)), 1) if all_db else None
    delta_db = round(rms_0_3 - med_db, 1) if rms_0_3 is not None and med_db is not None else None

    music_segs = list(rhythm_tracks.get("music_segments") or [])
    music_start_s = round(min(float(m[0]) for m in music_segs if len(m) >= 2), 2) if music_segs else None
    music_active_0_3 = any(
        _overlap_len(0.0, w3, float(m[0]), float(m[1])) > 0.0 for m in music_segs if len(m) >= 2
    )

    sfx_events = list(rhythm_tracks.get("sfx_events") or [])
    pauses = list(rhythm_tracks.get("pauses") or [])

    first_speech_onset = (
        round(float(timeline_context[0]["interval"]["start_s"]), 2) if timeline_context else None
    )
    chars_15 = sum(
        int(row["char_count"])
        for row in timeline_context
        if float(row["interval"]["start_s"]) < w15
    )
    chars_30 = sum(
        int(row["char_count"])
        for row in timeline_context
        if float(row["interval"]["start_s"]) < w30
    )
    cpm_15 = round(chars_15 / max(1e-3, w15 / 60.0), 1) if timeline_context else 0.0
    cpm_30 = round(chars_30 / max(1e-3, w30 / 60.0), 1) if timeline_context else 0.0

    audio_track = {
        "source": "tool_measured",
        "rms_0_3s_db": rms_0_3,
        "full_video_median_db": med_db,
        "rms_delta_vs_median_db": delta_db,
        "music_start_s": music_start_s,
        "music_active_0_3s": music_active_0_3,
        "sfx_count_0_3s": sum(1 for e in sfx_events if float(e["t"]) <= w3),
        "sfx_count_0_15s": sum(1 for e in sfx_events if float(e["t"]) <= w15),
        "sfx_count_0_30s": sum(1 for e in sfx_events if float(e["t"]) <= w30),
        "first_speech_onset_s": first_speech_onset,
        "speech_cpm_0_15s": cpm_15,
        "speech_cpm_0_30s": cpm_30,
        "pause_count_0_15s": sum(1 for p in pauses if float(p.get("end") or 0.0) <= w15),
    }

    # Content track (deterministic markers + short <=24 char snippets only)
    lines_15 = [row for row in timeline_context if float(row["interval"]["start_s"]) < w15]
    lines_30 = [row for row in timeline_context if float(row["interval"]["start_s"]) < w30]
    joined_15 = " ".join(str(r["text"]) for r in lines_15)
    joined_30 = " ".join(str(r["text"]) for r in lines_30)

    has_question = bool(_QUESTION_RE.search(joined_15))
    has_number = bool(_NUMBER_RE.search(joined_15))
    has_contrast = bool(_CONTRAST_RE.search(joined_15))
    has_direct = bool(_DIRECT_ADDRESS_RE.search(joined_15))

    markers: list[str] = []
    if has_question:
        markers.append("question")
    if has_number:
        markers.append("number")
    if has_contrast:
        markers.append("contrast_pivot")
    if has_direct:
        markers.append("direct_address")

    first_sentence: dict[str, Any] | None = None
    if timeline_context:
        r0 = timeline_context[0]
        first_sentence = {
            "line_id": r0["line_id"],
            "start_s": r0["interval"]["start_s"],
            "end_s": r0["interval"]["end_s"],
            "duration_s": r0["interval"]["duration_s"],
            "char_count": r0["char_count"],
            "snippet": _locate_snippet(str(r0["text"]), 24),
        }

    content_track = {
        "source": "tool_measured",
        "has_question": has_question,
        "has_number": has_number,
        "has_contrast_pivot": has_contrast,
        "has_direct_address": has_direct,
        "has_question_0_30s": bool(_QUESTION_RE.search(joined_30)),
        "has_number_0_30s": bool(_NUMBER_RE.search(joined_30)),
        "markers": markers,
        "first_sentence": first_sentence,
        "opening_line_snippets_0_15s": [
            {
                "line_id": r["line_id"],
                "start_s": r["interval"]["start_s"],
                "snippet": _locate_snippet(str(r["text"]), 24),
            }
            for r in lines_15[:6]
        ],
    }

    evidence_ids = _dedup_ids(
        [str(sp["shot_id"]) for sp in shots_15[:6]]
        + [str(r["line_id"]) for r in lines_15[:6]]
        + [str(m["event_id"]) for m in mot_0_15[:6]]
    )

    # Preserve existing Agent review if present
    hr_dict = _as_dict(_as_dict(existing_review_pack).get("hook_review"))
    scores = _as_dict(hr_dict.get("scores"))
    reviewed = bool(
        hr_dict.get("formula_id")
        or str(hr_dict.get("diagnosis") or "").strip()
        or any(v is not None for v in scores.values())
        or str(hr_dict.get("visual_hook") or "").strip()
        or str(hr_dict.get("content_hook") or "").strip()
    )
    agent_judgment = {
        "source": "agent_judgment",
        "reviewed": reviewed,
        "formula_id": hr_dict.get("formula_id"),
        "visual_hook": str(hr_dict.get("visual_hook") or ""),
        "audio_hook": str(hr_dict.get("audio_hook") or ""),
        "content_hook": str(hr_dict.get("content_hook") or ""),
        "retention_promise": str(hr_dict.get("retention_promise") or ""),
        "scores": scores,
        "diagnosis": str(hr_dict.get("diagnosis") or ""),
        "evidence_ids": _dedup_ids(list(hr_dict.get("evidence_ids") or []) + evidence_ids),
    }

    return {
        "windows": {
            "0_3s": make_interval(0.0, w3),
            "0_15s": make_interval(0.0, w15),
            "0_30s": make_interval(0.0, w30),
        },
        "visual_track": visual_track,
        "audio_track": audio_track,
        "content_track": content_track,
        "evidence_ids": evidence_ids,
        "agent_judgment": agent_judgment,
    }


def _detect_highlight_peaks(
    media_id: str,
    duration_s: float,
    rhythm_tracks: dict[str, Any],
    shot_performances: list[dict[str, Any]],
    timeline_context: list[dict[str, Any]],
    text_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect multi-modal composite z-score highlight peaks separated by >= max(12s, 4% dur)."""
    vc = rhythm_tracks.get("visual_change_curve") or []
    if len(vc) < 3:
        return []

    times = [float(pt[0]) for pt in vc]
    n_bins = len(times)
    step_s = float(rhythm_tracks.get("step_s") or (2.0 if duration_s > 120.0 else 0.5))

    def _align_curve(curve: list[Any]) -> list[float | None]:
        if len(curve) == n_bins:
            return [_safe_float(pt[1]) if isinstance(pt, (list, tuple)) and len(pt) >= 2 else None for pt in curve]
        return [None] * n_bins

    sfx_ts = [float(e["t"]) for e in (rhythm_tracks.get("sfx_events") or []) if _safe_float(e.get("t")) is not None]
    sfx_half_w = max(2.0, step_s * 1.5)
    sfx_burst: list[float | None] = [
        float(sum(1 for st in sfx_ts if abs(st - t) <= sfx_half_w)) for t in times
    ]

    signal_series: dict[str, list[float | None]] = {
        "visual_change": _align_curve(rhythm_tracks.get("visual_change_curve") or []),
        "motion_intensity": _align_curve(rhythm_tracks.get("motion_intensity_curve") or []),
        "speech_rate": _align_curve(rhythm_tracks.get("speech_rate_curve") or []),
        "prosody_pitch": _align_curve(rhythm_tracks.get("prosody_pitch_curve") or []),
        "audio_energy": _align_curve(rhythm_tracks.get("audio_energy_curve") or []),
        "text_density": _align_curve(rhythm_tracks.get("text_density_curve") or []),
        "sfx_burst": sfx_burst,
    }

    z_by_signal: dict[str, list[float | None]] = {}
    for sig_name, series in signal_series.items():
        valid = [v for v in series if v is not None]
        if len(valid) < 3:
            continue
        arr = np.array(valid, dtype=np.float64)
        std = float(np.std(arr))
        if std <= 1e-9:
            continue
        mean = float(np.mean(arr))
        z_by_signal[sig_name] = [
            round((float(v) - mean) / std, 3) if v is not None else None for v in series
        ]

    if not z_by_signal:
        return []

    comp_z: list[float] = []
    bin_z_maps: list[dict[str, float]] = []
    for i in range(n_bins):
        zm: dict[str, float] = {}
        for sig_name, z_arr in z_by_signal.items():
            zv = z_arr[i]
            if zv is not None:
                zm[sig_name] = zv
        bin_z_maps.append(zm)
        comp_z.append(float(sum(zm.values()) / len(zm)) if zm else 0.0)

    candidates: list[dict[str, Any]] = []
    for i in range(n_bins):
        cz = comp_z[i]
        left = comp_z[i - 1] if i > 0 else -1e9
        right = comp_z[i + 1] if i < n_bins - 1 else -1e9
        is_local_max = cz >= left and cz >= right and (cz > left or cz > right)
        if not is_local_max:
            continue
        zm = bin_z_maps[i]
        dom = sorted((k for k, v in zm.items() if v >= 1.0), key=lambda k: -zm[k])
        if cz >= 0.70 or (len(dom) >= 2 and cz >= 0.40):
            candidates.append(
                {
                    "idx": i,
                    "t": times[i],
                    "composite_z": round(cz, 2),
                    "dominant_signals": dom,
                    "signal_z_scores": {k: round(v, 2) for k, v in zm.items()},
                }
            )

    min_sep_s = max(12.0, duration_s * 0.04)
    candidates.sort(key=lambda c: (-float(c["composite_z"]), -len(c["dominant_signals"]), float(c["t"])))
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        if all(abs(float(cand["t"]) - float(s["t"])) >= min_sep_s for s in selected):
            selected.append(cand)
        if len(selected) >= 10:
            break

    selected.sort(key=lambda c: float(c["t"]))
    all_motion_events = [m for sp in shot_performances for m in (sp.get("motion_events") or [])]

    peaks: list[dict[str, Any]] = []
    half_span = max(2.0, step_s)
    for rank_idx, cand in enumerate(selected, start=1):
        t = float(cand["t"])
        shot = _find_shot_at(shot_performances, t)
        line = _find_line_near(timeline_context, t, max_dist_s=2.5)
        shot_id = str(shot["shot_id"]) if shot else None
        line_id = str(line["line_id"]) if line else None

        snippet = _locate_snippet(str(line["text"]), 24) if line else ""
        if not snippet:
            for ev in text_events:
                et0 = float(_safe_float(ev.get("t0"), 0.0) or 0.0)
                et1 = max(et0, float(_safe_float(ev.get("t1"), et0) or et0))
                if et0 - 1.0 <= t <= et1 + 1.0:
                    snippet = _locate_snippet(str(ev.get("text") or ""), 24)
                    if snippet:
                        break

        near_mots = [
            str(m["event_id"])
            for m in all_motion_events
            if abs(float(m["t0"]) - t) <= half_span
        ][:3]
        ev_ids = _dedup_ids([shot_id, line_id, *near_mots])

        peaks.append(
            {
                "event_id": scoped_id(media_id, "peak", rank_idx),
                "t": round(t, 2),
                "time_label": format_mmss(t),
                "interval": make_interval(max(0.0, t - half_span), min(duration_s, t + half_span)),
                "composite_z": cand["composite_z"],
                "dominant_signals": cand["dominant_signals"],
                "signal_z_scores": cand["signal_z_scores"],
                "shot_id": shot_id,
                "line_id": line_id,
                "snippet": snippet,
                "evidence_ids": ev_ids,
                "source": "tool_measured",
            }
        )
    return peaks


def _detect_rehook_candidates(
    media_id: str,
    duration_s: float,
    shot_performances: list[dict[str, Any]],
    timeline_context: list[dict[str, Any]],
    rhythm_tracks: dict[str, Any],
    text_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect mid-segment twist / re-hook candidates with >=2 co-occurring deterministic signals."""
    shot_durs = [float(sp["interval"]["duration_s"]) for sp in shot_performances if float(sp["interval"]["duration_s"]) > 0.0]
    median_shot_dur = float(statistics.median(shot_durs)) if shot_durs else 0.0

    # Line-level z-scores for speech rate & F0
    rates = [float(r["rate_cps"]) for r in timeline_context if r.get("rate_cps") is not None]
    f0s = [float(r["f0_hz"]) for r in timeline_context if r.get("f0_hz") is not None]
    rate_mean = float(np.mean(rates)) if len(rates) >= 3 else None
    rate_std = float(np.std(rates)) if len(rates) >= 3 else 0.0
    f0_mean = float(np.mean(f0s)) if len(f0s) >= 3 else None
    f0_std = float(np.std(f0s)) if len(f0s) >= 3 else 0.0

    sfx_ts = [float(e["t"]) for e in (rhythm_tracks.get("sfx_events") or []) if _safe_float(e.get("t")) is not None]
    text_ts = [float(_safe_float(e.get("t0"), 0.0) or 0.0) for e in text_events]
    all_motion_events = [m for sp in shot_performances for m in (sp.get("motion_events") or [])]
    mot_ts = [float(m["t0"]) for m in all_motion_events]
    pauses = list(rhythm_tracks.get("pauses") or [])

    def _eval_point(
        t: float,
        line: dict[str, Any] | None,
        shot: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if t < 1.0 or (duration_s > 4.0 and t > duration_s - 0.5):
            return None

        signals: list[str] = []
        bonus = 0.0
        txt = str(line["text"]) if line else ""

        # (a) Lexical pivot / question / contrast / number
        has_lex = bool(txt and _REHOOK_LEXICAL_RE.search(txt))
        if has_lex:
            signals.append("lexical_pivot")
            bonus += 0.15

        # (b) Pre-line pause >= 0.55s
        pause_val = _safe_float(line.get("pause_before_s")) if line else None
        if pause_val is None or pause_val < 0.55:
            near_p = [
                float(p["dur"])
                for p in pauses
                if t - 0.8 <= float(p.get("end") or -10.0) <= t + 0.4 and float(p.get("dur") or 0.0) >= 0.55
            ]
            if near_p:
                pause_val = max(near_p)
        if pause_val is not None and pause_val >= 0.55:
            signals.append("pre_line_pause")
            bonus += min(0.4, (pause_val - 0.5) * 0.3)

        # (c) Speech rate or F0 z-score >= 1.35
        max_z = 0.0
        if line is not None:
            rv = _safe_float(line.get("rate_cps"))
            if rv is not None and rate_mean is not None and rate_std > 1e-6:
                max_z = max(max_z, (rv - rate_mean) / rate_std)
            fv = _safe_float(line.get("f0_hz"))
            if fv is not None and f0_mean is not None and f0_std > 1e-6:
                max_z = max(max_z, (fv - f0_mean) / f0_std)
        if max_z >= 1.35:
            signals.append("prosody_surge")
            bonus += min(0.5, (max_z - 1.35) * 0.25)

        # (d) Micro-cut (shot.duration < 0.45 * median_shot_duration and < 2.0s)
        near_shots = [
            sp
            for sp in shot_performances
            if abs(float(sp["interval"]["start_s"]) - t) <= 0.8
        ]
        if shot is not None and shot not in near_shots:
            near_shots.append(shot)
        is_micro = False
        if median_shot_dur > 0.0:
            for sp in near_shots:
                sdur = float(sp["interval"]["duration_s"])
                if sdur > 0.0 and sdur < 0.45 * median_shot_dur and sdur < 2.0:
                    is_micro = True
                    break
        if is_micro:
            signals.append("micro_cut")
            bonus += 0.2

        # (e) Strong visual/scene jump (boundary_score >= 0.55 or non-cut transition)
        best_bscore = 0.0
        has_jump = False
        for sp in shot_performances:
            if int(sp["index"]) <= 1:
                continue
            st = float(sp["interval"]["start_s"])
            if abs(st - t) <= 0.8:
                tr = sp["transition_in"]
                bscore = _safe_float(tr.get("boundary_score"), 0.0) or 0.0
                tr_type = str(tr.get("type") or "cut").lower()
                if bscore >= 0.55 or tr_type not in ("cut", "start", ""):
                    has_jump = True
                    best_bscore = max(best_bscore, bscore)
        if has_jump:
            signals.append("strong_visual_jump")
            bonus += 0.2 + min(0.3, best_bscore * 0.25)

        # (f) SFX + text/motion arrival within ±0.35s
        has_sfx_arrival = False
        for st in sfx_ts:
            if abs(st - t) <= 0.35:
                has_vis = any(abs(tt - st) <= 0.35 or abs(tt - t) <= 0.35 for tt in text_ts) or any(
                    abs(mt - st) <= 0.35 or abs(mt - t) <= 0.35 for mt in mot_ts
                )
                if has_vis:
                    has_sfx_arrival = True
                    break
        if has_sfx_arrival:
            signals.append("sfx_visual_arrival")
            bonus += 0.3

        if len(signals) < 2:
            return None

        # Categorize deterministically
        if txt and _REHOOK_QUESTION_RE.search(txt):
            category = "新问题"
        elif txt and _REHOOK_NUMBER_RE.search(txt):
            category = "亮数字"
        elif txt and _REHOOK_CONTRAST_RE.search(txt):
            category = "反转"
        elif any(s in signals for s in ("strong_visual_jump", "micro_cut", "sfx_visual_arrival")):
            category = "画面大变化"
        else:
            category = "对比停顿"

        ref_shot = shot or _find_shot_at(shot_performances, t)
        shot_id = str(ref_shot["shot_id"]) if ref_shot else None
        line_id = str(line["line_id"]) if line else None
        near_mots = [str(m["event_id"]) for m in all_motion_events if abs(float(m["t0"]) - t) <= 0.8][:2]
        snippet = _locate_snippet(txt, 24)
        if not snippet and ref_shot is not None:
            snippet = f"{ref_shot['transition_in']['type']}@{format_mmss(t)}"

        return {
            "t": round(t, 2),
            "time_label": format_mmss(t),
            "signal_count": len(signals),
            "signals": signals,
            "score": round(len(signals) + bonus, 2),
            "suggested_category": category,
            "shot_id": shot_id,
            "line_id": line_id,
            "snippet": snippet,
            "evidence_ids": _dedup_ids([shot_id, line_id, *near_mots]),
            "source": "tool_measured",
        }

    raw_cands: list[dict[str, Any]] = []
    for row in timeline_context:
        t = float(row["interval"]["start_s"])
        cand = _eval_point(t, row, _find_shot_at(shot_performances, t))
        if cand is not None:
            raw_cands.append(cand)

    for sp in shot_performances:
        if int(sp["index"]) <= 1:
            continue
        t = float(sp["interval"]["start_s"])
        near_line = _find_line_near(timeline_context, t, max_dist_s=1.0)
        cand = _eval_point(t, near_line, sp)
        if cand is not None:
            raw_cands.append(cand)

    # Deduplicate within 8.0s windows keeping strongest signal count & score
    raw_cands.sort(key=lambda c: (-int(c["signal_count"]), -float(c["score"]), float(c["t"])))
    deduped: list[dict[str, Any]] = []
    for cand in raw_cands:
        if all(abs(float(cand["t"]) - float(kept["t"])) >= 8.0 for kept in deduped):
            deduped.append(cand)
        if len(deduped) >= 20:
            break

    out: list[dict[str, Any]] = []
    for rank, cand in enumerate(deduped, start=1):
        item = dict(cand)
        item["event_id"] = scoped_id(media_id, "rehook_cand", rank)
        item["rank"] = rank
        out.append(item)
    return out


def _build_ending_forensics(
    duration_s: float,
    shot_performances: list[dict[str, Any]],
    rhythm_tracks: dict[str, Any],
    timeline_context: list[dict[str, Any]],
    text_events: list[dict[str, Any]],
) -> dict[str, Any]:
    win_len = min(15.0, duration_s * 0.15)
    win_start = max(0.0, duration_s - win_len)
    win_span = max(0.1, duration_s - win_start)

    # Music ending mode & tail gap
    music_segs = [
        (float(m[0]), float(m[1]))
        for m in (rhythm_tracks.get("music_segments") or [])
        if isinstance(m, (list, tuple)) and len(m) >= 2
    ]
    if not music_segs:
        music_ending_mode = "silent_outro"
        music_tail_gap_s: float | None = None
    else:
        last_m_end = max(b for _, b in music_segs)
        tail_gap = max(0.0, duration_s - last_m_end)
        music_tail_gap_s = round(tail_gap, 2)
        last10_start = max(0.0, duration_s - 10.0)
        has_music_last10 = any(_overlap_len(last10_start, duration_s, a, b) > 0.0 for a, b in music_segs)
        if not has_music_last10:
            music_ending_mode = "silent_outro"
        elif tail_gap > 2.0:
            music_ending_mode = "cuts_before_end"
        else:
            music_ending_mode = "ends_with_video"

    # Energy fade (last 3s RMS minus preceding 7s RMS)
    energy_curve = rhythm_tracks.get("audio_energy_curve") or []
    t_cut_3 = max(0.0, duration_s - 3.0)
    t_cut_10 = max(0.0, duration_s - 10.0)
    last3_db = [
        float(pt[1])
        for pt in energy_curve
        if len(pt) >= 2 and pt[1] is not None and float(pt[0]) >= t_cut_3
    ]
    prev7_db = [
        float(pt[1])
        for pt in energy_curve
        if len(pt) >= 2 and pt[1] is not None and t_cut_10 <= float(pt[0]) < t_cut_3
    ]
    energy_fade_db = (
        round((sum(last3_db) / len(last3_db)) - (sum(prev7_db) / len(prev7_db)), 1)
        if last3_db and prev7_db
        else None
    )

    # Freeze endcard detection (last shot dup_ratio >= 0.75)
    last_shot_dup_ratio: float | None = None
    if shot_performances:
        last_shot = shot_performances[-1]
        last_shot_dup_ratio = (last_shot.get("camera_motion") or {}).get("cv_features", {}).get("dup_ratio")
    freeze_endcard_detected = bool(last_shot_dup_ratio is not None and float(last_shot_dup_ratio) >= 0.75)

    # Speech deceleration ratio & final pause
    speech_deceleration_ratio: float | None = None
    final_pause_s: float | None = None
    if timeline_context:
        last_speech_end = max(float(r["interval"]["end_s"]) for r in timeline_context)
        final_pause_s = round(max(0.0, duration_s - last_speech_end), 2)

        end_chars = 0.0
        for r in timeline_context:
            ls0 = float(r["interval"]["start_s"])
            ls1 = max(ls0 + 0.05, float(r["interval"]["end_s"]))
            ov = _overlap_len(win_start, duration_s, ls0, ls1)
            if ov > 0.0:
                end_chars += float(r["char_count"]) * (ov / max(0.05, ls1 - ls0))
        end_cpm = end_chars / (win_span / 60.0)

        sr_curve = rhythm_tracks.get("speech_rate_curve") or []
        nonzero_cpms = [float(pt[1]) for pt in sr_curve if len(pt) >= 2 and float(pt[1]) > 0.0]
        if nonzero_cpms:
            med_cpm = float(statistics.median(nonzero_cpms))
        else:
            total_chars = sum(int(r["char_count"]) for r in timeline_context)
            med_cpm = total_chars / max(1e-3, duration_s / 60.0)
        if med_cpm > 1e-6:
            speech_deceleration_ratio = round(end_cpm / med_cpm, 3)

    # CTA markers in final window (ASR + OCR)
    cta_markers: list[dict[str, Any]] = []
    seen_cta: set[tuple[str, str, int]] = set()
    final_lines: list[dict[str, Any]] = []
    for row in timeline_context:
        s0 = float(row["interval"]["start_s"])
        s1 = max(s0 + 0.05, float(row["interval"]["end_s"]))
        if _overlap_len(win_start, duration_s, s0, s1) > 0.0:
            final_lines.append(row)
            for m in _CTA_RE.finditer(str(row["text"])):
                kw = m.group(0)
                key = ("asr", kw, round(s0))
                if key not in seen_cta:
                    seen_cta.add(key)
                    cta_markers.append(
                        {
                            "source_modality": "asr",
                            "t": round(s0, 2),
                            "time_label": format_mmss(s0),
                            "keyword": kw,
                            "line_id": row["line_id"],
                            "snippet": _locate_snippet(str(row["text"]), 24),
                        }
                    )

    for ev in text_events:
        t0 = float(_safe_float(ev.get("t0"), 0.0) or 0.0)
        t1 = max(t0 + 0.05, float(_safe_float(ev.get("t1"), t0) or t0))
        if _overlap_len(win_start, duration_s, t0, t1) > 0.0:
            txt = str(ev.get("text") or "")
            for m in _CTA_RE.finditer(txt):
                kw = m.group(0)
                key = ("ocr", kw, round(t0))
                if key not in seen_cta:
                    seen_cta.add(key)
                    cta_markers.append(
                        {
                            "source_modality": "ocr",
                            "t": round(t0, 2),
                            "time_label": format_mmss(t0),
                            "keyword": kw,
                            "line_id": None,
                            "snippet": _locate_snippet(txt, 24),
                        }
                    )

    final_shots = [
        sp
        for sp in shot_performances
        if _overlap_len(
            win_start,
            duration_s,
            float(sp["interval"]["start_s"]),
            max(float(sp["interval"]["end_s"]), float(sp["interval"]["start_s"]) + 0.01),
        )
        > 0.0
    ]
    evidence_ids = _dedup_ids(
        [str(sp["shot_id"]) for sp in final_shots[-6:]]
        + [str(r["line_id"]) for r in final_lines[-6:]]
    )

    return {
        "source": "tool_measured",
        "window": make_interval(win_start, duration_s),
        "music_ending_mode": music_ending_mode,
        "music_tail_gap_s": music_tail_gap_s,
        "energy_fade_db": energy_fade_db,
        "freeze_endcard_detected": freeze_endcard_detected,
        "last_shot_dup_ratio": last_shot_dup_ratio,
        "speech_deceleration_ratio": speech_deceleration_ratio,
        "final_pause_s": final_pause_s,
        "cta_detected": len(cta_markers) > 0,
        "cta_markers": cta_markers,
        "evidence_ids": evidence_ids,
    }


def _build_stage2_constraints(
    duration_s: float,
    timeline_context: list[dict[str, Any]],
    rhythm_tracks: dict[str, Any],
    av_associations: dict[str, Any],
    human_feel: dict[str, Any],
    agent_rehooks: list[dict[str, Any]],
    rehook_candidates: list[dict[str, Any]],
    highlight_peaks: list[dict[str, Any]],
) -> dict[str, Any]:
    # Clause length distribution (median + IQR)
    clause_lens: list[int] = []
    for row in timeline_context:
        for part in re.split(r"[。！？!?，,]+", str(row["text"])):
            cnt = count_spoken_units(part)
            if cnt > 0:
                clause_lens.append(cnt)

    if clause_lens:
        arr_c = np.array(clause_lens, dtype=np.float64)
        med_c = round(float(np.median(arr_c)), 1)
        target_clause_median: float | None = med_c
        if len(clause_lens) >= 2:
            q25, q75 = np.percentile(arr_c, [25, 75])
            target_clause_iqr: list[float] | None = [round(float(q25), 1), round(float(q75), 1)]
        else:
            target_clause_iqr = [med_c, med_c]
    else:
        target_clause_median = None
        target_clause_iqr = None

    # Target CPM range (25th-75th percentile of active speech bins)
    sr_curve = rhythm_tracks.get("speech_rate_curve") or []
    active_cpms = [float(pt[1]) for pt in sr_curve if len(pt) >= 2 and float(pt[1]) > 0.0]
    if len(active_cpms) >= 2:
        p25, p75 = np.percentile(np.array(active_cpms, dtype=np.float64), [25, 75])
        target_cpm_range: list[float] | None = [round(float(p25), 1), round(float(p75), 1)]
    elif len(active_cpms) == 1:
        target_cpm_range = [round(active_cpms[0] * 0.85, 1), round(active_cpms[0] * 1.15, 1)]
    else:
        target_cpm_range = None

    # Recommended sync rule strictly from AV association statistics
    pairs = (av_associations.get("pairs") or {}) if isinstance(av_associations, dict) else {}
    sent_p = pairs.get("visual_change_to_sentence_start") or {}
    word_p = pairs.get("visual_change_to_word_start") or {}
    beat_p = pairs.get("music_beat_to_cut") or {}
    sfx_tr_p = pairs.get("sfx_to_transition") or {}

    if bool(word_p.get("statistically_elevated")):
        sync_rule = "word_level_sync"
        sync_detail = (
            f"画面变化与字起始存在统计显著关联（高于置换基线 {word_p.get('excess_pct', 0):+.1f} 百分点），"
            "建议关键重音字卡点切画面。"
        )
    elif bool(sent_p.get("statistically_elevated")):
        sync_rule = "sentence_start_sync"
        sync_detail = (
            f"画面变化显著对齐句子开头（高于置换基线 {sent_p.get('excess_pct', 0):+.1f} 百分点），"
            "按句首排动效与换画即可，无需逐字卡点。"
        )
    elif bool(beat_p.get("statistically_elevated")):
        sync_rule = "beat_synced_cuts"
        sync_detail = (
            f"切镜显著落在配乐节拍上（高于置换基线 {beat_p.get('excess_pct', 0):+.1f} 百分点），"
            "建议按配乐拍点剪辑。"
        )
    elif bool(sfx_tr_p.get("statistically_elevated")):
        sync_rule = "sfx_transition_anchored"
        sync_detail = (
            f"音效显著伴随转场边界出现（高于置换基线 {sfx_tr_p.get('excess_pct', 0):+.1f} 百分点），"
            "建议转场处统一配短促过门音效。"
        )
    else:
        sync_rule = "visual_autonomous"
        sync_detail = "画面变化与字/句/拍点均无高于置换基线的显著锁定，按内容语义自由推进即可。"

    # BGM duty cycle %
    m_spans = [
        (float(m[0]), float(m[1]))
        for m in (rhythm_tracks.get("music_segments") or [])
        if isinstance(m, (list, tuple)) and len(m) >= 2
    ]
    merged_music = _merge_intervals(m_spans)
    music_total_s = sum(max(0.0, min(duration_s, b) - max(0.0, a)) for a, b in merged_music)
    bgm_duty_cycle_pct = round(min(100.0, (music_total_s / max(0.1, duration_s)) * 100.0), 1)

    # Re-hook target interval
    ref_times: list[float] = []
    if len(agent_rehooks) >= 2:
        ref_times = sorted(float(r["t"]) for r in agent_rehooks if _safe_float(r.get("t")) is not None)
    elif len(rehook_candidates) >= 2:
        ref_times = sorted(float(r["t"]) for r in rehook_candidates)
    elif len(highlight_peaks) >= 2:
        ref_times = sorted(float(p["t"]) for p in highlight_peaks)

    gaps = [ref_times[i] - ref_times[i - 1] for i in range(1, len(ref_times)) if ref_times[i] > ref_times[i - 1]]
    rehook_interval_target_s = round(float(statistics.median(gaps)), 1) if gaps else None

    fp_ratio = float((human_feel.get("first_person_judgments") or {}).get("ratio") or 0.0)
    nums_per_min = float((human_feel.get("numbers") or {}).get("per_minute") or 0.0)

    return {
        "source": "tool_measured",
        "target_clause_chars_median": target_clause_median,
        "target_clause_chars_iqr": target_clause_iqr,
        "target_cpm_range": target_cpm_range,
        "recommended_sync_rule": sync_rule,
        "recommended_sync_rule_detail": sync_detail,
        "bgm_duty_cycle_pct": bgm_duty_cycle_pct,
        "rehook_interval_target_s": rehook_interval_target_s,
        "first_person_ratio": round(fp_ratio, 3),
        "numbers_per_min": round(nums_per_min, 1),
    }


def build_structure_blueprint(
    run_dir: Path,
    rea_breakdown: dict[str, Any],
    *,
    run_envelope: dict[str, Any],
    speech_segments: list[dict[str, Any]],
    prosody_data: dict[str, Any] | None = None,
    text_events: list[dict[str, Any]] | None = None,
    performance: dict[str, Any] | None = None,
    existing_breakdown_tasks: dict[str, Any] | None = None,
    existing_review_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build v2.0 Structure Blueprint: hook forensics, peaks, re-hooks, ending, timeline & fusion."""
    media_id = str(run_envelope.get("media_id") or "m_unknown")

    if text_events is None:
        asset_pack_raw = _load_json_if_exists(run_dir / "asset_pack.json")
        resolved_text_events, _ = extract_text_events(
            run_dir,
            rea_breakdown,
            asset_pack_raw if isinstance(asset_pack_raw, dict) else {},
        )
    else:
        resolved_text_events = list(text_events)

    perf = (
        performance
        if isinstance(performance, dict) and performance.get("rhythm_tracks_v2")
        else build_performance_timeline(
            run_dir,
            rea_breakdown,
            run_envelope=run_envelope,
            speech_segments=speech_segments,
            prosody_data=prosody_data,
            text_events=resolved_text_events,
        )
    )

    shot_performances: list[dict[str, Any]] = list(perf.get("shot_performances") or [])
    rhythm_tracks: dict[str, Any] = dict(perf.get("rhythm_tracks_v2") or {})
    av_associations: dict[str, Any] = dict(perf.get("av_associations") or {})
    duration_s = max(
        0.1,
        float(
            _safe_float(rhythm_tracks.get("duration"))
            or _safe_float(run_envelope.get("duration_s"))
            or 1.0
        ),
    )

    norm_lines = _normalize_prosody_lines(speech_segments, prosody_data)
    timeline_context = _build_timeline_context(
        media_id=media_id,
        lines=norm_lines,
        shot_performances=shot_performances,
        text_events=resolved_text_events,
        sfx_events=list(rhythm_tracks.get("sfx_events") or []),
        music_segments=list(rhythm_tracks.get("music_segments") or []),
    )

    # 1. Opening Hook Forensics
    opening_hook = _build_opening_hook(
        duration_s=duration_s,
        shot_performances=shot_performances,
        rhythm_tracks=rhythm_tracks,
        timeline_context=timeline_context,
        text_events=resolved_text_events,
        existing_review_pack=existing_review_pack,
    )

    # 2. Multi-Modal Highlight Peaks
    highlight_peaks = _detect_highlight_peaks(
        media_id=media_id,
        duration_s=duration_s,
        rhythm_tracks=rhythm_tracks,
        shot_performances=shot_performances,
        timeline_context=timeline_context,
        text_events=resolved_text_events,
    )

    # 3. Mid-Segment Re-hook Candidates
    rehook_candidates = _detect_rehook_candidates(
        media_id=media_id,
        duration_s=duration_s,
        shot_performances=shot_performances,
        timeline_context=timeline_context,
        rhythm_tracks=rhythm_tracks,
        text_events=resolved_text_events,
    )

    # 4. Ending & CTA Forensics
    ending_forensics = _build_ending_forensics(
        duration_s=duration_s,
        shot_performances=shot_performances,
        rhythm_tracks=rhythm_tracks,
        timeline_context=timeline_context,
        text_events=resolved_text_events,
    )

    # 5. Reuse boundary_candidates & human_feel from rhythm_engine
    scenes_data = _load_json_if_exists(run_dir / "rea" / "frames" / "scenes.json")
    words, pauses = extract_word_timeline(speech_segments)
    if not pauses:
        pauses = list(rhythm_tracks.get("pauses") or [])
    seg_for_bounds = speech_segments if speech_segments else norm_lines
    boundary_candidates = detect_boundary_candidates(
        duration_s,
        seg_for_bounds,
        pauses,
        rea_breakdown,
        scenes_data if isinstance(scenes_data, dict) else None,
    )

    pitch_measured = bool((prosody_data or {}).get("pitch_measured")) or any(
        r.get("f0_hz") is not None for r in timeline_context
    )
    pitch_warning = (prosody_data or {}).get("warning") if isinstance(prosody_data, dict) else None
    human_feel = compute_human_feel_appendix(
        norm_lines,
        duration_s,
        pitch_measured=pitch_measured,
        pitch_warning=str(pitch_warning) if pitch_warning else None,
    )

    # 6. Segment & Methodology Fusion (importing Agent judgments with strict provenance + evidence_ids)
    prev_tasks = existing_breakdown_tasks if isinstance(existing_breakdown_tasks, dict) else {}
    visual_events = extract_visual_events(rea_breakdown)

    raw_segments = list(prev_tasks.get("segments") or [])
    measured_rows, segment_warnings = (
        compute_segment_metrics(
            raw_segments,
            duration_s,
            visual_events,
            words,
            pauses,
            rea_breakdown,
            resolved_text_events,
        )
        if raw_segments
        else ([], [])
    )

    fused_segments: list[dict[str, Any]] = []
    for row in measured_rows:
        seg_idx = int(row["index"])
        a = float(row["start_s"])
        b = max(a, float(row["end_s"]))
        ov_shots = [
            str(sp["shot_id"])
            for sp in shot_performances
            if _overlap_len(a, b, float(sp["interval"]["start_s"]), float(sp["interval"]["end_s"])) > 0.0
        ]
        ov_peaks = [
            str(pk["event_id"])
            for pk in highlight_peaks
            if a <= float(pk["t"]) <= b
        ]
        ov_lines = [
            str(ln["line_id"])
            for ln in timeline_context
            if _overlap_len(
                a,
                b,
                float(ln["interval"]["start_s"]),
                max(float(ln["interval"]["end_s"]), float(ln["interval"]["start_s"]) + 0.05),
            )
            > 0.0
        ]
        ev_ids = _dedup_ids(ov_shots[:8] + ov_peaks + ov_lines[:8])
        fused_segments.append(
            {
                "segment_id": scoped_id(media_id, "seg", seg_idx),
                "index": seg_idx,
                "source": "agent_judgment",
                "interval": make_interval(a, b),
                "time_range": row["time_range"],
                "title": row["title"],
                "role": row["role"],
                "persuasion": row["persuasion"],
                "evidence": row["evidence"],
                "transition_to_next": row["transition_to_next"],
                "measured": {
                    "source": "tool_measured",
                    "duration_s": row["duration_s"],
                    "share_pct": row["share_pct"],
                    "share_label": row["share_label"],
                    "cuts_per_min": row["cuts_per_min"],
                    "visual_changes_per_min": row["visual_changes_per_min"],
                    "chars_per_min": row["chars_per_min"],
                    "music_ratio_pct": row["music_ratio_pct"],
                    "leading_pause_s": row["leading_pause_s"],
                    "new_text_count": row["new_text_count"],
                },
                "evidence_ids": ev_ids,
            }
        )

    seg_measured_ev = _dedup_ids(
        [ev for seg in fused_segments for ev in (seg.get("evidence_ids") or [])[:2]]
    )
    skeleton_str = str(prev_tasks.get("structure_skeleton") or "").strip()
    structure_skeleton = {
        "source": "agent_judgment",
        "reviewed": bool(skeleton_str),
        "value": skeleton_str,
        "evidence_ids": seg_measured_ev[:24],
    }

    raw_rehooks = list(prev_tasks.get("rehooks") or [])
    fused_rehooks: list[dict[str, Any]] = []
    for rh_idx, rh in enumerate(raw_rehooks, start=1):
        if not isinstance(rh, dict):
            continue
        t = max(0.0, float(_safe_float(rh.get("t"), 0.0) or 0.0))
        shot = _find_shot_at(shot_performances, t)
        line = _find_line_near(timeline_context, t, max_dist_s=2.5)
        near_peaks = [str(pk["event_id"]) for pk in highlight_peaks if abs(float(pk["t"]) - t) <= 5.0]
        near_cands = [str(rc["event_id"]) for rc in rehook_candidates if abs(float(rc["t"]) - t) <= 5.0]
        ev_ids = _dedup_ids(
            [
                str(shot["shot_id"]) if shot else None,
                str(line["line_id"]) if line else None,
                *near_peaks,
                *near_cands,
            ]
        )
        fused_rehooks.append(
            {
                "rehook_id": scoped_id(media_id, "rehook", rh_idx),
                "source": "agent_judgment",
                "t": round(t, 2),
                "time_label": format_mmss(t),
                "type": str(rh.get("type") or "").strip(),
                "note": str(rh.get("note") or "").strip(),
                "evidence_ids": ev_ids,
            }
        )

    raw_rr = _as_dict(prev_tasks.get("rhythm_rules"))
    rr_default = {
        "fast_slow_alternation": "",
        "boundary_signal_summary": "",
        "rehook_interval_analysis": "",
        "music_usage_pattern": "",
        "speech_rate_changes": "",
        "reusable_rules": [],
    }
    rr_merged = {**rr_default, **raw_rr}
    rr_reviewed = any(
        bool(v) if isinstance(v, list) else bool(str(v or "").strip())
        for v in rr_merged.values()
    )
    rhythm_rules = {
        "source": "agent_judgment",
        "reviewed": rr_reviewed,
        **rr_merged,
        "evidence_ids": _dedup_ids(
            seg_measured_ev[:16]
            + [pk["event_id"] for pk in highlight_peaks[:5]]
        ),
    }

    raw_pn = _as_dict(prev_tasks.get("production_notes"))
    pn_default = {
        "visual_types_by_segment": [],
        "content_to_visual_rules": [],
        "layer_anatomy_examples": [],
        "text_fx_layers": "",
        "motion_sequencing_examples": [],
        "effect_library_entries": [],
    }
    pn_merged = {**pn_default, **raw_pn}
    pn_reviewed = any(
        bool(v) if isinstance(v, list) else bool(str(v or "").strip())
        for v in pn_merged.values()
    )
    production_notes = {
        "source": "agent_judgment",
        "reviewed": pn_reviewed,
        **pn_merged,
        "evidence_ids": _dedup_ids([str(sp["shot_id"]) for sp in shot_performances[:10]]),
    }

    # 7. Deterministic Stage-2 Constraints
    stage2_constraints = _build_stage2_constraints(
        duration_s=duration_s,
        timeline_context=timeline_context,
        rhythm_tracks=rhythm_tracks,
        av_associations=av_associations,
        human_feel=human_feel,
        agent_rehooks=fused_rehooks,
        rehook_candidates=rehook_candidates,
        highlight_peaks=highlight_peaks,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "run_envelope": run_envelope,
        "media_id": media_id,
        "opening_hook": opening_hook,
        "highlight_peaks": highlight_peaks,
        "rehook_candidates": rehook_candidates,
        "ending_forensics": ending_forensics,
        "timeline_context": timeline_context,
        "boundary_candidates": boundary_candidates,
        "human_feel": human_feel,
        "structure_skeleton": structure_skeleton,
        "segments": fused_segments,
        "segment_warnings": segment_warnings,
        "rehooks": fused_rehooks,
        "rhythm_rules": rhythm_rules,
        "production_notes": production_notes,
        "stage2_constraints": stage2_constraints,
    }
