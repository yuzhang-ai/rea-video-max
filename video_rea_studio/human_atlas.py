"""Human-facing ultra-minimal visual atlas outputs (`overview_atlas.png`, `rhythm_atlas.png`, `atlas.html`).

Strictly enforces the v2.0 dual-output contract:
- Only writes files in `HUMAN_VIDEO_ALLOWLIST` under `out_dir / "human"`.
- Zero full verbatim transcript, zero raw shot table, zero contact sheets, zero external CDN requests.
- Visually separates `〔工具测量〕` (cyan/emerald/indigo/teal) from `〔Agent 判断〕` (amber/rose).
"""

from __future__ import annotations

import html
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from video_rea_studio.config import resolve_chinese_font
from video_rea_studio.rhythm_engine import format_mmss
from video_rea_studio.v2_schema import HUMAN_VIDEO_ALLOWLIST
from video_rea_studio.visuals import compute_energy_scale, load_font

# ---------------------------------------------------------------------------
# Color System: Cool spectrum = 〔工具测量〕, Warm spectrum = 〔Agent 判断〕
# ---------------------------------------------------------------------------
BG_CANVAS = "#090e1a"
CARD_BG = "#111827"
CARD_BG_ALT = "#141d2f"
CARD_BORDER = "#1f2e45"
GRID_LINE = "#1e293b"
GUIDE_LINE = "#334155"
TEXT_PRIMARY = "#f8fafc"
TEXT_SECONDARY = "#cbd5e1"
TEXT_MUTED = "#94a3b8"

TOOL_CYAN = "#38bdf8"
TOOL_BRIGHT_CYAN = "#22d3ee"
TOOL_EMERALD = "#10b981"
TOOL_MINT = "#34d399"
TOOL_SKY = "#60a5fa"
TOOL_INDIGO = "#818cf8"
TOOL_TEAL = "#2dd4bf"
TOOL_NEUTRAL = "#64748b"

AGENT_AMBER = "#f59e0b"
AGENT_ROSE = "#f43f5e"
AGENT_ROSE_SOFT = "#fda4af"

_SEG_FILLS: tuple[str, ...] = (
    "#1b2d47",
    "#18363c",
    "#28264c",
    "#2e2b20",
    "#193830",
    "#35233a",
)

_TPL_COLORS: tuple[str, ...] = (
    "#38bdf8",
    "#10b981",
    "#818cf8",
    "#2dd4bf",
    "#60a5fa",
    "#a78bfa",
    "#475569",
)

_TRANSITION_COLORS: dict[str, str] = {
    "cut": "#38bdf8",
    "start": "#64748b",
    "dissolve": "#818cf8",
    "fade": "#2dd4bf",
    "fade_in": "#2dd4bf",
    "fade_out": "#14b8a6",
    "wipe": "#10b981",
    "slide": "#60a5fa",
    "zoom": "#22d3ee",
}

_AV_PAIR_ZH: dict[str, str] = {
    # 9 canonical v2.0 audiovisual association pairs
    "visual_change_to_sentence_start": "画面变化 × 句首",
    "visual_change_to_word_start": "画面变化 × 单字",
    "sfx_to_transition": "音效 × 转场切点",
    "sfx_to_motion_event": "音效 × 镜内动效",
    "sfx_to_text_onset": "音效 × 文字弹出",
    "sfx_to_sticker": "音效 × 贴纸出现",
    "music_beat_to_cut": "节拍 × 切镜",
    "music_beat_to_motion_event": "节拍 × 镜内动效",
    "prosody_peak_to_text_onset": "语调重音 × 文字",
    # Legacy / alias keys
    "cut_to_sentence_start": "切镜 × 句首",
    "visual_change_to_sfx": "画面变化 × 音效",
    "visual_change_to_beat": "画面变化 × 节拍",
    "cut_to_beat": "切镜 × 节拍",
    "cut_to_sfx": "切镜 × 音效",
    "text_enter_to_sentence_start": "新文字 × 句首",
    "text_enter_to_sfx": "新文字 × 音效",
    "motion_to_speech": "镜内动效 × 口播",
    "sfx_to_visual_change": "音效 × 画面变化",
    "sfx_to_cut": "音效 × 切镜",
}

_SIGNAL_ZH: dict[str, str] = {
    "visual_change": "画面",
    "motion_intensity": "动效",
    "speech_rate": "语速",
    "prosody_pitch": "语调",
    "audio_energy": "响度",
    "text_density": "文字",
    "sfx_burst": "音效",
}

_ENDING_MODE_ZH: dict[str, str] = {
    "silent_outro": "纯干声收尾（末尾无配乐）",
    "cuts_before_end": "配乐提前收尾",
    "ends_with_video": "配乐随片尾同步结束",
}

_RES_STR_RE = re.compile(r"(\d+)\s*[xX×]\s*(\d+)")


# ---------------------------------------------------------------------------
# Defensive Parsing & Normalization Helpers
# ---------------------------------------------------------------------------
def _resolve_font(font_path: Path | None) -> Path | None:
    if font_path is not None and font_path.is_file():
        return font_path
    return resolve_chinese_font()


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _safe_opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _short(text: str, max_chars: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(1, max_chars - 1)] + "…"


def _parse_resolution(run_envelope: dict[str, Any]) -> tuple[int, int]:
    res = run_envelope.get("resolution")
    if isinstance(res, dict):
        return int(_safe_float(res.get("width"), 0)), int(_safe_float(res.get("height"), 0))
    if isinstance(res, str):
        m = _RES_STR_RE.search(res)
        if m:
            return int(m.group(1)), int(m.group(2))
    return 0, 0


def _extract_duration(run_envelope: dict[str, Any], rhythm_tracks_v2: dict[str, Any]) -> float:
    d = _safe_float(run_envelope.get("duration_s"), 0.0)
    if d <= 0.0:
        d = _safe_float(rhythm_tracks_v2.get("duration"), 0.0)
    return max(1.0, d)


def _extract_tempo_bpm(
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
) -> float | None:
    """Resolve tempo BPM from timeline, audio provenance, or median beat IBI (>4 beats)."""
    audio_prov = _as_dict(assets_manifest.get("audio_provenance"))
    music_prov = _as_dict(audio_prov.get("music"))
    tracks_v2 = _as_dict(performance_timeline.get("rhythm_tracks_v2"))

    for cand in (
        performance_timeline.get("tempo_bpm"),
        audio_prov.get("tempo_bpm"),
        music_prov.get("tempo_bpm"),
        tracks_v2.get("tempo_bpm"),
    ):
        val = _safe_opt_float(cand)
        if val is not None and val > 0.0:
            return val

    raw_beats = tracks_v2.get("beats")
    if isinstance(raw_beats, list) and len(raw_beats) > 4:
        beat_ts = sorted(
            val
            for b in raw_beats
            if (val := _safe_opt_float(b)) is not None and val >= 0.0
        )
        if len(beat_ts) > 4:
            diffs = [
                beat_ts[i + 1] - beat_ts[i]
                for i in range(len(beat_ts) - 1)
                if 0.15 <= (beat_ts[i + 1] - beat_ts[i]) <= 2.5
            ]
            if not diffs:
                diffs = [
                    beat_ts[i + 1] - beat_ts[i]
                    for i in range(len(beat_ts) - 1)
                    if (beat_ts[i + 1] - beat_ts[i]) > 0.05
                ]
            if diffs:
                med_ibi = statistics.median(diffs)
                if med_ibi > 0.0:
                    est_bpm = 60.0 / med_ibi
                    if 30.0 <= est_bpm <= 300.0:
                        return round(est_bpm, 1)
    return None


def _normalize_curve(
    raw: Any,
    duration: float,
    *,
    allow_none: bool = False,
) -> list[tuple[float, float | None]]:
    """Parse curve points from (t, v), [t, v], dict, or flat numeric sequence."""
    if not isinstance(raw, list) or not raw:
        return []
    out: list[tuple[float, float | None]] = []
    n = len(raw)
    for idx, item in enumerate(raw):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            t_val = _safe_float(item[0], (idx / max(1, n - 1)) * duration)
            v_val = _safe_opt_float(item[1])
            if v_val is not None or allow_none:
                out.append((t_val, v_val))
        elif isinstance(item, dict):
            t_val = _safe_float(
                item.get("t") if item.get("t") is not None else item.get("t_s"),
                (idx / max(1, n - 1)) * duration,
            )
            raw_v = None
            for k in ("v", "value", "val", "db", "dbfs", "hz", "f0", "f0_hz", "rate", "density", "score"):
                if k in item:
                    raw_v = item[k]
                    break
            v_val = _safe_opt_float(raw_v)
            if v_val is not None or allow_none:
                out.append((t_val, v_val))
        elif isinstance(item, (int, float)) or item is None:
            t_val = (idx / max(1, n - 1)) * duration
            v_val = _safe_opt_float(item)
            if v_val is not None or allow_none:
                out.append((t_val, v_val))
    out.sort(key=lambda pt: pt[0])
    return out


def _as_dict(raw: Any) -> dict[str, Any]:
    return raw if isinstance(raw, dict) else {}


def _normalize_music_segments(raw: Any) -> list[tuple[float, float]]:
    if not isinstance(raw, list):
        return []
    out: list[tuple[float, float]] = []
    for seg in raw:
        if isinstance(seg, (list, tuple)) and len(seg) >= 2:
            a, b = _safe_float(seg[0]), _safe_float(seg[1])
            if b > a:
                out.append((a, b))
        elif isinstance(seg, dict):
            iv = _as_dict(seg.get("interval")) or seg
            a = _safe_float(iv.get("start_s") if iv.get("start_s") is not None else iv.get("start"))
            b = _safe_float(iv.get("end_s") if iv.get("end_s") is not None else iv.get("end"))
            if b > a:
                out.append((a, b))
    return out


def _normalize_sfx_times(raw: Any) -> list[float]:
    if not isinstance(raw, list):
        return []
    out: list[float] = []
    for item in raw:
        if isinstance(item, (int, float)):
            out.append(_safe_float(item))
        elif isinstance(item, dict):
            t_v = item.get("t") if item.get("t") is not None else item.get("t_s")
            if t_v is not None:
                out.append(_safe_float(t_v))
    return sorted(out)


def _extract_agent_judgment(structure_blueprint: dict[str, Any]) -> dict[str, Any]:
    """Unify Agent judgments from either nested `agent_judgment` or top-level `structure_engine` keys."""
    aj = _as_dict(structure_blueprint.get("agent_judgment"))
    raw_skel = aj.get("structure_skeleton") or structure_blueprint.get("structure_skeleton")
    skel_str = str(raw_skel.get("value") if isinstance(raw_skel, dict) else (raw_skel or "")).strip()
    segments = list(aj.get("segments") or structure_blueprint.get("segments") or [])
    rehooks = list(aj.get("rehooks") or structure_blueprint.get("rehooks") or [])
    rr = _as_dict(aj.get("rhythm_rules") or structure_blueprint.get("rhythm_rules"))
    pn = _as_dict(aj.get("production_notes") or structure_blueprint.get("production_notes"))
    hook_r = _as_dict(
        aj.get("hook_review") or _as_dict(structure_blueprint.get("opening_hook")).get("agent_judgment")
    )
    end_r = _as_dict(
        aj.get("ending_review") or _as_dict(structure_blueprint.get("ending_forensics")).get("agent_judgment")
    )
    reviewed = bool(
        aj.get("review_applied")
        or segments
        or rehooks
        or skel_str
        or hook_r.get("reviewed")
        or end_r.get("reviewed")
        or rr.get("reviewed")
    )
    return {
        "review_applied": reviewed,
        "structure_skeleton": skel_str,
        "segments": segments,
        "rehooks": rehooks,
        "rhythm_rules": rr,
        "production_notes": pn,
        "hook_review": hook_r,
        "ending_review": end_r,
    }


def _normalize_segments(raw_segments: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    dur_safe = max(1.0, duration)
    for idx, seg in enumerate(raw_segments, start=1):
        if not isinstance(seg, dict):
            continue
        iv = _as_dict(seg.get("interval"))
        meas = _as_dict(seg.get("measured"))
        a = _safe_float(
            seg.get("start_s") if seg.get("start_s") is not None else iv.get("start_s", seg.get("start")),
            0.0,
        )
        b = _safe_float(
            seg.get("end_s") if seg.get("end_s") is not None else iv.get("end_s", seg.get("end")),
            a,
        )
        b = max(a, min(dur_safe, b))
        span = max(0.0, b - a)
        share_raw = seg.get("share_pct") if seg.get("share_pct") is not None else meas.get("share_pct")
        share = _safe_float(share_raw, round((span / dur_safe) * 100.0, 1))
        share_lbl = str(
            seg.get("share_label")
            or meas.get("share_label")
            or (f"{round(share)}%" if share >= 1.0 else f"{share:.1f}%")
        )
        out.append({
            "index": int(_safe_float(seg.get("index"), idx)),
            "start_s": round(a, 2),
            "end_s": round(b, 2),
            "duration_s": round(span, 1),
            "time_range": str(seg.get("time_range") or f"{format_mmss(a)}–{format_mmss(b)}"),
            "share_pct": round(share, 1),
            "share_label": share_lbl,
            "title": str(seg.get("title") or f"段落 {idx}").strip(),
            "role": _short(str(seg.get("role") or ""), 80),
            "persuasion": _short(str(seg.get("persuasion") or ""), 80),
            "evidence": _short(str(seg.get("evidence") or ""), 80),
            "transition_to_next": _short(str(seg.get("transition_to_next") or ""), 40),
            "cuts_per_min": _safe_opt_float(
                seg.get("cuts_per_min") if seg.get("cuts_per_min") is not None else meas.get("cuts_per_min")
            ),
            "visual_changes_per_min": _safe_opt_float(
                seg.get("visual_changes_per_min")
                if seg.get("visual_changes_per_min") is not None
                else meas.get("visual_changes_per_min")
            ),
            "chars_per_min": _safe_opt_float(
                seg.get("chars_per_min") if seg.get("chars_per_min") is not None else meas.get("chars_per_min")
            ),
            "music_ratio_pct": _safe_opt_float(
                seg.get("music_ratio_pct")
                if seg.get("music_ratio_pct") is not None
                else meas.get("music_ratio_pct")
            ),
        })
    out.sort(key=lambda r: (r["start_s"], r["index"]))
    return out


def _normalize_highlights(raw_highlights: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, h in enumerate(raw_highlights, start=1):
        if not isinstance(h, dict):
            continue
        t_val = _safe_float(h.get("t") if h.get("t") is not None else h.get("t_s"), 0.0)
        raw_sigs = h.get("dominant_signals") or h.get("signals") or h.get("contributing_signals") or []
        signals = [_SIGNAL_ZH.get(str(s).strip(), str(s).strip()) for s in raw_sigs if str(s or "").strip()]
        label = str(
            h.get("label")
            or h.get("summary")
            or h.get("reason")
            or ("+".join(signals[:3]) or "多信号峰值")
        )
        out.append({
            "peak_id": str(h.get("event_id") or h.get("peak_id") or h.get("id") or f"peak_{idx:02d}"),
            "t": round(t_val, 2),
            "time_label": format_mmss(t_val),
            "score": round(_safe_float(h.get("score") if h.get("score") is not None else h.get("composite_z"), 0.0), 2),
            "signals": signals[:4],
            "label": _short(label, 32),
            "shot_id": str(h.get("shot_id") or ""),
        })
    out.sort(key=lambda r: r["t"])
    return out


def _normalize_rehooks(raw_rehooks: list[dict[str, Any]], *, is_candidate: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rehooks, start=1):
        if not isinstance(r, dict):
            continue
        t_val = _safe_float(r.get("t") if r.get("t") is not None else r.get("t_s"), 0.0)
        rtype = str(r.get("type") or r.get("kind") or r.get("candidate_type") or "再钩").strip()
        note = str(r.get("note") or r.get("summary") or r.get("mechanism") or r.get("cue") or "").strip()
        out.append({
            "id": str(r.get("event_id") or r.get("rehook_id") or r.get("candidate_id") or r.get("id") or f"rehook_{idx:02d}"),
            "t": round(t_val, 2),
            "time_label": format_mmss(t_val),
            "type": _short(rtype, 14),
            "note": _short(note, 64),
            "score": round(_safe_float(r.get("score"), 0.0), 2),
            "is_candidate": is_candidate,
        })
    out.sort(key=lambda r: r["t"])
    return out


def _normalize_av_associations(raw: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if isinstance(raw, list):
        items = [x for x in raw if isinstance(x, dict)]
    elif isinstance(raw, dict):
        pairs = raw.get("pairs")
        if isinstance(pairs, list):
            items = [x for x in pairs if isinstance(x, dict)]
        elif isinstance(pairs, dict):
            for k, v in pairs.items():
                if isinstance(v, dict):
                    row = dict(v)
                    row.setdefault("pair", str(k))
                    items.append(row)
        elif isinstance(raw.get("associations"), list):
            items = [x for x in raw["associations"] if isinstance(x, dict)]
        else:
            for k, v in raw.items():
                if isinstance(v, dict) and ("measured_rate" in v or "excess_pct" in v or "z_score" in v):
                    row = dict(v)
                    row.setdefault("pair", str(k))
                    items.append(row)

    out: list[dict[str, Any]] = []
    for row in items:
        pair = str(row.get("pair") or row.get("name") or "unknown").strip()
        meas = _safe_float(row.get("measured_rate"), 0.0)
        base = _safe_float(row.get("baseline_mean"), 0.0)
        excess = _safe_opt_float(row.get("excess_pct"))
        if excess is None:
            excess = round((meas - base) * 100.0, 1)
        z = _safe_float(row.get("z_score"), 0.0)
        sample_n = int(_safe_float(row.get("sample_n"), 0))
        elev = bool(row.get("statistically_elevated")) or (z >= 2.0 and excess > 0.0)
        label_zh = str(row.get("label_zh") or _AV_PAIR_ZH.get(pair) or pair.replace("_", " "))
        out.append({
            "pair": pair,
            "label_zh": _short(label_zh, 20),
            "measured_rate": round(meas, 3),
            "baseline_mean": round(base, 3),
            "excess_pct": round(excess, 1),
            "z_score": round(z, 2),
            "sample_n": sample_n,
            "statistically_elevated": elev,
        })
    out.sort(key=lambda r: (not r["statistically_elevated"], -r["excess_pct"]))
    return out


def _normalize_palette(raw_palette: Any) -> list[str]:
    if not isinstance(raw_palette, list):
        return []
    out: list[str] = []
    for item in raw_palette:
        hx = ""
        if isinstance(item, str):
            hx = item.strip()
        elif isinstance(item, dict):
            hx = str(item.get("hex") or item.get("color") or "").strip()
        if hx.startswith("#") and len(hx) in (4, 7):
            out.append(hx)
    return out[:5]


def _extract_templates(assets_manifest: dict[str, Any], duration: float) -> list[dict[str, Any]]:
    raw_tpls = list(assets_manifest.get("template_clusters") or [])
    dur_safe = max(1.0, duration)
    out: list[dict[str, Any]] = []
    for idx, tpl in enumerate(raw_tpls, start=1):
        if not isinstance(tpl, dict):
            continue
        tid = str(tpl.get("asset_id") or tpl.get("id") or f"T{idx}")
        alias = str(tpl.get("display_alias") or tpl.get("alias") or tid).strip()
        members = list(tpl.get("member_shot_ids") or [])
        occ = int(_safe_float(tpl.get("occurrence_count"), len(members) or 1))
        tdur = _safe_float(tpl.get("total_duration_s") or tpl.get("duration_s"), 0.0)
        share = round(min(100.0, (tdur / dur_safe) * 100.0), 1) if tdur > 0.0 else 0.0
        plbl = tpl.get("production_label")
        if isinstance(plbl, dict):
            plbl_str = str(plbl.get("label_zh") or plbl.get("label") or "")
        else:
            plbl_str = str(plbl or "")
        raw_refs = tpl.get("recreation_refs")
        refs: list[str] = []
        if isinstance(raw_refs, dict):
            if raw_refs.get("note"):
                refs.append(str(raw_refs["note"]))
            route = raw_refs.get("route")
            if isinstance(route, list) and route:
                refs.append(" / ".join(str(x) for x in route[:3] if x))
            elif isinstance(route, str) and route.strip():
                refs.append(route.strip())
            if raw_refs.get("rule") and not refs:
                refs.append(str(raw_refs["rule"]))
        elif isinstance(raw_refs, list):
            refs = [
                str(r.get("route") or r.get("note") or r) if isinstance(r, dict) else str(r)
                for r in raw_refs
                if r
            ]
        out.append({
            "asset_id": tid,
            "short_id": f"T{idx}",
            "display_alias": _short(alias, 24),
            "occurrence_count": occ,
            "total_duration_s": round(tdur, 1),
            "share_pct": share,
            "production_label": _short(plbl_str, 18),
            "palette": _normalize_palette(tpl.get("dominant_palette")),
            "source_status": str(tpl.get("source_status") or "unknown"),
            "rights_status": str(tpl.get("rights_status") or "unknown"),
            "recreation_ref": _short(refs[0], 48) if refs else "可用同类模板重建",
        })
    out.sort(key=lambda r: (-r["total_duration_s"], -r["occurrence_count"]))
    return out


def _extract_bom_counts(
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
) -> dict[str, int]:
    summary = _as_dict(assets_manifest.get("summary"))
    by_kind = _as_dict(summary.get("counts_by_kind"))
    assets = list(assets_manifest.get("assets") or [])
    templates = list(assets_manifest.get("template_clusters") or [])
    sfx_motifs = list(assets_manifest.get("sfx_motifs") or [])
    tm = _as_dict(assets_manifest.get("text_motion_summary") or performance_timeline.get("text_motion_summary"))

    embedded = int(_safe_float(summary.get("embedded_count") or summary.get("embedded") or by_kind.get("embedded_asset"), -1))
    if embedded < 0:
        embedded = sum(
            1
            for a in assets
            if isinstance(a, dict)
            and (str(a.get("representation") or "") == "embedded_original" or str(a.get("kind") or "") == "embedded_asset")
        )
    stickers = int(_safe_float(summary.get("stickers_count") or summary.get("stickers") or by_kind.get("sticker_overlay"), -1))
    if stickers < 0:
        stickers = sum(
            1
            for a in assets
            if isinstance(a, dict)
            and str(a.get("kind") or "").lower() in ("sticker", "sticker_overlay", "hud", "overlay", "badge", "icon")
        )
    tracked_text = int(
        _safe_float(
            tm.get("total_tracks")
            or tm.get("total_text_tracks")
            or tm.get("track_count")
            or tm.get("tracked_count")
            or tm.get("total_cues")
            or summary.get("text_tracks_count"),
            0,
        )
    )
    return {
        "templates": int(_safe_float(summary.get("template_count"), len(templates))),
        "embedded": embedded,
        "stickers": stickers,
        "sfx_motifs": int(_safe_float(summary.get("sfx_motif_count") or by_kind.get("sfx_motif"), len(sfx_motifs))),
        "tracked_text": tracked_text,
        "total_assets": int(_safe_float(summary.get("total_assets"), len(assets))),
    }


def _extract_transitions(performance_timeline: dict[str, Any]) -> list[tuple[str, int]]:
    summary = _as_dict(performance_timeline.get("summary"))
    raw_counts = performance_timeline.get("transition_counts") or summary.get("transition_counts")
    counts: dict[str, int] = {}
    if isinstance(raw_counts, dict) and raw_counts:
        for k, v in raw_counts.items():
            c = int(_safe_float(v, 0))
            if c > 0:
                counts[str(k)] = c
    else:
        for sh in performance_timeline.get("shot_performances") or []:
            if not isinstance(sh, dict):
                continue
            tr = sh.get("transition_in")
            tname = str(tr.get("type") if isinstance(tr, dict) else (tr or "cut"))
            counts[tname] = counts.get(tname, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


def _extract_top3_rules(
    structure_blueprint: dict[str, Any],
    performance_timeline: dict[str, Any],
    assets_manifest: dict[str, Any],
    duration: float,
) -> tuple[list[str], str]:
    aj = _extract_agent_judgment(structure_blueprint)
    rr = _as_dict(aj.get("rhythm_rules"))
    reusable = [str(x).strip() for x in (rr.get("reusable_rules") or []) if str(x).strip()]
    if reusable:
        return [_short(r, 96) for r in reusable[:3]], "Agent判断"

    # Fallback: deterministic concise rules synthesized from tool measurements
    rules: list[str] = []
    av = _normalize_av_associations(performance_timeline.get("av_associations"))
    elev = [a for a in av if a["statistically_elevated"]]
    if elev:
        top_av = elev[0]
        rules.append(_short(f"{top_av['label_zh']}超随机基线 +{top_av['excess_pct']:.1f}%，优先对齐该轴", 72))
    elif av:
        rules.append(_short("视听未强锁字/拍，按语义句首推进更自然", 72))

    shots = list(performance_timeline.get("shot_performances") or [])
    if shots:
        cpm = round((max(0, len(shots) - 1) / max(0.05, duration / 60.0)), 1)
        rules.append(_short(f"全片 {len(shots)} 镜（{cpm} 刀/分），复用前3模板稳风格", 72))

    audio_prov = assets_manifest.get("audio_provenance") or {}
    m_ratio = _safe_opt_float(audio_prov.get("music_ratio_pct"))
    duck = performance_timeline.get("ducking_analysis") or {}
    if duck.get("measured") and duck.get("ducking_db") is not None:
        rules.append(_short(f"配乐人声让位约 {duck['ducking_db']} dB，保持口播清晰", 72))
    elif m_ratio is not None:
        rules.append(_short(f"配乐覆盖 {round(m_ratio)}%，段落换场配合音效留白", 72))

    while len(rules) < 3:
        defaults = [
            "前3秒先立视觉锚点与核心问题，少寒暄",
            "每45–60秒安排高光变化或新问题再钩",
            "结尾干净收束与明确单一动作，不拖尾",
        ]
        cand = defaults[len(rules)]
        if cand not in rules:
            rules.append(cand)
        else:
            break
    return rules[:3], "工具实测提炼"


def _extract_four_cards(
    run_envelope: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
) -> dict[str, dict[str, str]]:
    dur = _extract_duration(run_envelope, performance_timeline.get("rhythm_tracks_v2") or {})
    aj = _extract_agent_judgment(structure_blueprint)
    hook_m = _as_dict(structure_blueprint.get("opening_hook"))
    hook_r = _as_dict(aj.get("hook_review"))
    end_m = _as_dict(structure_blueprint.get("ending_forensics"))
    end_r = _as_dict(aj.get("ending_review"))

    highlights = _normalize_highlights(list(structure_blueprint.get("highlight_peaks") or []))
    rehooks = _normalize_rehooks(list(aj.get("rehooks") or []), is_candidate=False)
    rehook_cands = _normalize_rehooks(list(structure_blueprint.get("rehook_candidates") or []), is_candidate=True)

    # 1. Opening Hook
    hook_win = _safe_float(hook_m.get("window_s"), min(3.0, dur))
    vt = _as_dict(hook_m.get("visual_track"))
    hook_shots = hook_m.get("hook_shots") or hook_m.get("shots_in_window") or vt.get("shots_0_3s") or []
    hook_shot_n = len(hook_shots) if isinstance(hook_shots, list) else int(_safe_float(hook_shots, 1))
    hook_type = str(hook_r.get("hook_type") or hook_r.get("formula_id") or "").strip()
    hook_verdict = str(hook_r.get("verdict") or hook_r.get("diagnosis") or hook_r.get("mechanism") or hook_r.get("content_hook") or "").strip()
    if hook_r and (hook_type or hook_verdict):
        hook_card = {
            "title": "开头 Hook",
            "source_kind": "agent",
            "badge": "Agent判断",
            "timing": f"0:00–{format_mmss(hook_win)}",
            "headline": _short(hook_type or "开篇钩子已复核", 22),
            "detail": _short(hook_verdict or f"前{hook_win:.0f}s {hook_shot_n}镜", 44),
        }
    else:
        hook_sum = str(hook_m.get("summary") or f"前{hook_win:.0f}s 含 {max(1, hook_shot_n)} 镜切入")
        hook_card = {
            "title": "开头 Hook",
            "source_kind": "tool",
            "badge": "工具测量",
            "timing": f"0:00–{format_mmss(hook_win)}",
            "headline": _short(f"前{hook_win:.0f}s · {max(1, hook_shot_n)} 镜开场", 22),
            "detail": _short(hook_sum, 44),
        }

    # 2. Top Highlight Peak
    if highlights:
        top_pk = max(highlights, key=lambda p: p["score"])
        pk_sigs_zh = "+".join(top_pk["signals"][:4]) or top_pk["label"]
        pk_head_lbl = top_pk["label"]
        if pk_head_lbl == "多信号峰值" and top_pk["signals"]:
            pk_head_lbl = "+".join(top_pk["signals"][:3])
        peak_card = {
            "title": "Top 高光 ▲",
            "source_kind": "tool",
            "badge": "工具测量",
            "timing": top_pk["time_label"],
            "headline": _short(f"峰值分 {top_pk['score']:.2f} · {pk_head_lbl}", 26),
            "detail": _short(f"共振信号: {pk_sigs_zh}（全片共 {len(highlights)} 处高光）", 48),
        }
    else:
        peak_card = {
            "title": "Top 高光 ▲",
            "source_kind": "tool",
            "badge": "工具测量",
            "timing": "—",
            "headline": "节奏平稳（无尖峰）",
            "detail": "未检出明显多轨共振峰值",
        }

    # 3. Core Twist / Re-hook
    if rehooks:
        mid_rh = rehooks[len(rehooks) // 2] if len(rehooks) > 1 else rehooks[0]
        twist_card = {
            "title": "核心反转 / 再钩 ◆",
            "source_kind": "agent",
            "badge": "Agent判断",
            "timing": mid_rh["time_label"],
            "headline": _short(f"[{mid_rh['type']}] 全片 {len(rehooks)} 处再钩", 24),
            "detail": _short(mid_rh["note"] or "中段节奏拉升与注意力回收", 44),
        }
    elif rehook_cands:
        top_cand = max(rehook_cands, key=lambda c: c["score"])
        twist_card = {
            "title": "再钩候选 ◆",
            "source_kind": "tool",
            "badge": "工具候选",
            "timing": top_cand["time_label"],
            "headline": _short(f"检出 {len(rehook_cands)} 处再钩候选", 24),
            "detail": _short(top_cand["note"] or f"候选类型: {top_cand['type']}（待 Agent 确认）", 44),
        }
    else:
        twist_card = {
            "title": "反转 / 再钩 ◆",
            "source_kind": "agent",
            "badge": "待复核",
            "timing": "—",
            "headline": "待 Agent 标注再钩点",
            "detail": "填写 review_contract.json 后刷新显示",
        }

    # 4. Ending Forensics
    end_win_obj = _as_dict(end_m.get("window"))
    end_start_opt = _safe_opt_float(end_win_obj.get("start_s"))
    end_win = _safe_float(
        end_m.get("window_s") if end_m.get("window_s") is not None else end_win_obj.get("duration_s"),
        min(10.0, dur),
    )
    end_start = end_start_opt if end_start_opt is not None else max(0.0, dur - end_win)
    if end_r and (end_r.get("ending_type") or end_r.get("verdict") or end_r.get("cta_mechanism")):
        end_card = {
            "title": "结尾收束",
            "source_kind": "agent",
            "badge": "Agent判断",
            "timing": f"{format_mmss(end_start)}–{format_mmss(dur)}",
            "headline": _short(str(end_r.get("ending_type") or "结尾复核完成"), 22),
            "detail": _short(str(end_r.get("verdict") or end_r.get("cta_mechanism") or ""), 48),
        }
    else:
        mode_key = str(end_m.get("music_ending_mode") or "").strip()
        mode_zh = _ENDING_MODE_ZH.get(mode_key, "")
        cta_markers = [m for m in (end_m.get("cta_markers") or []) if isinstance(m, dict)]
        cta_sigs = end_m.get("cta_signals") or []
        final_dur = _safe_opt_float(end_m.get("final_shot_duration_s"))
        decel = _safe_opt_float(end_m.get("speech_deceleration_ratio"))
        fade_db = _safe_opt_float(end_m.get("energy_fade_db"))
        end_sum = str(end_m.get("summary") or "").strip()
        if not end_sum:
            parts: list[str] = []
            if decel is not None:
                pct_sp = round(decel * 100)
                if decel < 0.95:
                    parts.append(f"语速放缓至 {pct_sp}%")
                elif decel > 1.05:
                    parts.append(f"语速加快至 {pct_sp}%")
                else:
                    parts.append("语速平稳")
            if cta_markers:
                kws = list(dict.fromkeys(str(m.get("keyword") or "").strip() for m in cta_markers if str(m.get("keyword") or "").strip()))
                if kws:
                    parts.append(f"CTA线索({'/'.join(kws[:2])})")
                else:
                    parts.append(f"CTA信号 {len(cta_markers)}处")
            elif cta_sigs:
                parts.append(f"CTA信号 {len(cta_sigs)}处")
            if end_m.get("freeze_endcard_detected"):
                parts.append("定格尾卡")
            if fade_db is not None and fade_db <= -3.0:
                parts.append(f"音量渐弱 {fade_db:.1f}dB")
            elif end_m.get("music_fade"):
                parts.append("配乐淡出")
            if final_dur is not None:
                parts.append(f"尾镜 {final_dur:.1f}s")
            end_sum = " · ".join(parts) if parts else "自然收尾"
        end_headline = mode_zh if mode_zh else f"尾段 {format_mmss(end_start)}–{format_mmss(dur)}"
        end_card = {
            "title": "结尾收束",
            "source_kind": "tool",
            "badge": "工具测量",
            "timing": f"{format_mmss(end_start)}–{format_mmss(dur)}",
            "headline": _short(end_headline, 24),
            "detail": _short(end_sum, 48),
        }

    return {"hook": hook_card, "peak": peak_card, "twist": twist_card, "ending": end_card}


def _downsample_curve(
    curve: list[tuple[float, float | None]],
    max_pts: int = 180,
) -> list[list[float | None]]:
    if not curve:
        return []
    if len(curve) <= max_pts:
        return [[round(t, 2), (round(v, 2) if v is not None else None)] for t, v in curve]
    step = (len(curve) - 1) / float(max_pts - 1)
    out: list[list[float | None]] = []
    for i in range(max_pts):
        idx = min(len(curve) - 1, round(i * step))
        t, v = curve[idx]
        out.append([round(t, 2), (round(v, 2) if v is not None else None)])
    return out


# ---------------------------------------------------------------------------
# Pillow Drawing Helpers
# ---------------------------------------------------------------------------
def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_obj: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_px: int,
) -> str:
    if max_px <= 10 or not text:
        return ""
    if draw.textlength(text, font=font_obj) <= max_px:
        return text
    cur = text
    while len(cur) > 1 and draw.textlength(cur + "…", font=font_obj) > max_px:
        cur = cur[:-1]
    return cur + "…" if draw.textlength(cur + "…", font=font_obj) <= max_px else cur


def _wrap_text_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_obj: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_px: int,
    *,
    max_lines: int = 2,
) -> list[str]:
    """Wrap CJK/EN text cleanly into up to `max_lines` fitting within `max_px`."""
    clean = " ".join(str(text or "").split())
    if not clean or max_px <= 16 or max_lines <= 0:
        return []
    if max_lines == 1 or draw.textlength(clean, font=font_obj) <= max_px:
        return [_fit_text(draw, clean, font_obj, max_px)]

    lines: list[str] = []
    idx = 0
    n = len(clean)
    while idx < n and len(lines) < max_lines:
        if len(lines) == max_lines - 1:
            lines.append(_fit_text(draw, clean[idx:].lstrip(), font_obj, max_px))
            break
        cur = ""
        end = idx
        while end < n:
            cand = cur + clean[end]
            if draw.textlength(cand, font=font_obj) <= max_px:
                cur = cand
                end += 1
            else:
                break
        if not cur:
            cur = clean[idx]
            end = idx + 1
        # Avoid splitting mid-ASCII word when a clean space/punctuation break is nearby
        if end < n and clean[end - 1].isascii() and clean[end - 1].isalnum() and clean[end].isascii() and clean[end].isalnum():
            back = cur.rfind(" ")
            if back > len(cur) // 2:
                cur = cur[:back]
                end = idx + back + 1
        lines.append(cur.rstrip())
        idx = end
        while idx < n and clean[idx] == " ":
            idx += 1
    return lines


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font_obj: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    bg: str,
    fg: str,
    border: str | None = None,
    pad_x: int = 10,
    pad_y: int = 4,
    radius: int = 8,
) -> int:
    tw = int(draw.textlength(text, font=font_obj))
    bbox = draw.textbbox((0, 0), text, font=font_obj)
    th = max(12, bbox[3] - bbox[1])
    x1 = x + tw + pad_x * 2
    y1 = y + th + pad_y * 2
    draw.rounded_rectangle([x, y, x1, y1], radius=radius, fill=bg, outline=border or bg, width=1)
    draw.text((x + pad_x, y + pad_y - bbox[1] // 3), text, fill=fg, font=font_obj)
    return x1


def _draw_area_curve(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    baseline_y: int,
    *,
    fill_color: str,
    line_color: str,
    width: int = 2,
) -> None:
    if len(points) >= 2:
        poly = [(points[0][0], baseline_y), *points, (points[-1][0], baseline_y)]
        draw.polygon(poly, fill=fill_color)
        draw.line(points, fill=line_color, width=width)
    elif len(points) == 1:
        px, py = points[0]
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=line_color)


# ---------------------------------------------------------------------------
# Export 1: 10-Track Rhythm Atlas PNG (1800 x 1260)
# ---------------------------------------------------------------------------
def render_rhythm_atlas_png(
    rhythm_tracks_v2: dict[str, Any],
    segments: list[dict[str, Any]],
    highlights: list[dict[str, Any]],
    rehooks: list[dict[str, Any]],
    out_path: Path,
    *,
    title: str = "视频节奏图谱",
    font_path: Path | None = None,
) -> Path:
    """Render a 1800x1260 10-track shared-time-axis PNG separating Tool Measured vs Agent Judgment."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_font = _resolve_font(font_path)
    duration = max(1.0, _safe_float(rhythm_tracks_v2.get("duration"), 1.0))

    segs = _normalize_segments(segments, duration)
    pks = _normalize_highlights(highlights)
    rhs = _normalize_rehooks(rehooks)

    w, h = 1800, 1260
    pad_l, pad_r = 204, 52
    plot_w = w - pad_l - pad_r

    img = Image.new("RGB", (w, h), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    font_title = load_font(resolved_font, 24)
    font_sub = load_font(resolved_font, 13)
    font_lbl = load_font(resolved_font, 14)
    font_small = load_font(resolved_font, 12)
    font_tiny = load_font(resolved_font, 11)

    def x_at(t: float) -> int:
        return round(pad_l + (max(0.0, min(duration, t)) / duration) * plot_w)

    # Header
    draw.text(
        (24, 14),
        _fit_text(draw, f"10轨节奏图谱｜{title}（全长 {format_mmss(duration)}）", font_title, 1080),
        fill=TEXT_PRIMARY,
        font=font_title,
    )
    px = 24
    px = _draw_pill(
        draw, px, 48, "〔工具测量〕青/绿/靛/青绿 = 客观信号 (轨2–9 & 高光▲)", font_tiny,
        bg="#0c2638", fg="#7dd3fc", border="#0284c7",
    ) + 12
    _draw_pill(
        draw, px, 48, "〔Agent 判断〕琥珀/玫瑰 = 结构段落 (轨1) & 反转再钩 (◆)", font_tiny,
        bg="#331814", fg="#fda4af", border="#be123c",
    )

    # 10 Track definitions: (y0, y1, title, source_tag, tag_color)
    tracks: list[tuple[int, int, str, str, str]] = [
        (84, 152, "1. 结构段落", "Agent判断", AGENT_AMBER),
        (162, 268, "2. 画面变化 & 切镜", "工具测量", TOOL_CYAN),
        (278, 376, "3. 镜内动效 / 光流", "工具测量", TOOL_BRIGHT_CYAN),
        (386, 484, "4. 口播语速 (字/分)", "工具测量", TOOL_EMERALD),
        (494, 592, "5. 语调起伏 (F0 Hz)", "工具测量", TOOL_MINT),
        (602, 672, "6. 气口停顿", "工具测量", TOOL_CYAN),
        (682, 782, "7. 音频能量包络", "工具测量", TOOL_SKY),
        (792, 870, "8. 配乐段 & 节拍线", "工具测量", TOOL_INDIGO),
        (880, 988, "9. 音效点 & 新文字", "工具测量", TOOL_TEAL),
        (998, 1184, "10. 高光▲ & 反转◆", "工具+Agent", AGENT_ROSE),
    ]

    tick_step = 5.0 if duration <= 45.0 else (10.0 if duration <= 120.0 else (15.0 if duration <= 240.0 else 30.0))
    tick_positions: list[tuple[float, int]] = []
    t_tick = 0.0
    while t_tick <= duration + 0.01:
        tick_positions.append((t_tick, x_at(t_tick)))
        t_tick += tick_step

    top_y, bot_y = tracks[0][0], tracks[-1][1]

    # Draw track frames + left captions
    for y0, y1, lbl, tag, tag_c in tracks:
        is_agent = tag == "Agent判断"
        bg = CARD_BG_ALT if is_agent else CARD_BG
        border = "#4b3826" if is_agent else CARD_BORDER
        draw.rectangle([pad_l, y0, pad_l + plot_w, y1], fill=bg, outline=border, width=1)
        ym = (y0 + y1) // 2
        draw.text((18, ym - 16), lbl, fill=TEXT_PRIMARY, font=font_lbl)
        if tag == "工具+Agent":
            draw.text((18, ym + 4), "[▲工具 / ◆Agent]", fill=AGENT_ROSE_SOFT, font=font_tiny)
        else:
            draw.text((18, ym + 4), f"[{tag}]", fill=tag_c, font=font_tiny)

    # Shared vertical time ticks & segment boundaries
    for _, tx in tick_positions:
        draw.line([(tx, top_y), (tx, bot_y)], fill=GRID_LINE, width=1)
    for seg in segs:
        sx = x_at(seg["start_s"])
        if sx > pad_l + 2:
            draw.line([(sx, top_y), (sx, bot_y)], fill=GUIDE_LINE, width=1)

    # Track 1: Segments (Agent Judgment)
    y0, y1 = tracks[0][0], tracks[0][1]
    if segs:
        for idx, seg in enumerate(segs):
            x0 = x_at(seg["start_s"])
            x1 = max(x0 + 3, x_at(seg["end_s"]))
            fill_c = _SEG_FILLS[idx % len(_SEG_FILLS)]
            draw.rectangle([x0 + 1, y0 + 2, x1 - 1, y1 - 2], fill=fill_c, outline="#64748b", width=1)
            draw.rectangle([x0 + 1, y0 + 2, x1 - 1, y0 + 5], fill=AGENT_AMBER)
            sw = x1 - x0
            if sw >= 96:
                draw.text((x0 + 6, y0 + 11), _fit_text(draw, seg["title"], font_small, sw - 12), fill=TEXT_PRIMARY, font=font_small)
                draw.text(
                    (x0 + 6, y0 + 34),
                    _fit_text(draw, f"{seg['time_range']} ({seg['share_label']})", font_tiny, sw - 12),
                    fill=TEXT_SECONDARY,
                    font=font_tiny,
                )
            elif sw >= 42:
                draw.text((x0 + 4, y0 + 12), _fit_text(draw, seg["title"], font_tiny, sw - 8), fill=TEXT_PRIMARY, font=font_tiny)
                draw.text((x0 + 4, y0 + 35), seg["share_label"], fill=TEXT_SECONDARY, font=font_tiny)
            elif sw >= 18:
                draw.text((x0 + 3, y0 + 16), f"#{seg['index']}", fill=TEXT_PRIMARY, font=font_tiny)
    else:
        draw.text((pad_l + 14, y0 + 24), "（待 Agent 填写 review_contract.json 分段后显示结构色块）", fill=TEXT_MUTED, font=font_small)

    # Track 2: Visual change & cuts (Tool Measured — ticks strictly below header strip y0+22)
    y0, y1 = tracks[1][0], tracks[1][1]
    vis_curve = _normalize_curve(rhythm_tracks_v2.get("visual_change_curve"), duration)
    vis_vals = [v for _, v in vis_curve if v is not None]
    vis_max = max(vis_vals + [24.0]) * 1.15
    cuts = [_safe_float(c) for c in (rhythm_tracks_v2.get("cuts") or [])]
    for ct in cuts:
        cx = x_at(ct)
        draw.line([(cx, y0 + 22), (cx, y0 + 34)], fill="#7dd3fc", width=1)
    vis_span_h = max(24, y1 - y0 - 44)
    vis_pts = [(x_at(t), round(y1 - 6 - (v / vis_max) * vis_span_h)) for t, v in vis_curve if v is not None]
    _draw_area_curve(draw, vis_pts, y1 - 2, fill_color="#0c3654", line_color=TOOL_CYAN, width=2)
    for frac in (0.5, 0.9):
        ry = round(y1 - 6 - frac * vis_span_h)
        draw.line([(pad_l, ry), (pad_l + plot_w, ry)], fill=GRID_LINE, width=1)
        draw.text((pad_l + plot_w - 72, ry - 12), f"{round(vis_max * frac)}次/分", fill="#7dd3fc", font=font_tiny)
    draw.text((pad_l + 8, y0 + 4), f"顶竖线=切镜 ({len(cuts)}处) | 曲线=画面变化密度 (峰值 {round(max(vis_vals, default=0.0))} 次/分)", fill=TEXT_MUTED, font=font_tiny)

    # Track 3: Motion intensity / optical flow (Tool Measured)
    y0, y1 = tracks[2][0], tracks[2][1]
    mot_curve = _normalize_curve(rhythm_tracks_v2.get("motion_intensity_curve"), duration)
    mot_vals = [v for _, v in mot_curve if v is not None]
    if mot_vals:
        mot_max = max(max(mot_vals), 100.0) if max(mot_vals) > 1.5 else 1.0
        mot_pts = [(x_at(t), round(y1 - 8 - (v / mot_max) * (y1 - y0 - 26))) for t, v in mot_curve if v is not None]
        _draw_area_curve(draw, mot_pts, y1 - 2, fill_color="#083344", line_color=TOOL_BRIGHT_CYAN, width=2)
        for frac in (0.5, 0.9):
            ry = round(y1 - 8 - frac * (y1 - y0 - 26))
            lbl_v = f"{round(mot_max * frac * (100 if mot_max <= 1.0 else 1))}"
            draw.text((pad_l + plot_w - 42, ry - 12), lbl_v, fill="#67e8f9", font=font_tiny)
        peak_disp = round(max(mot_vals) * (100 if mot_max <= 1.0 else 1), 1)
        draw.text((pad_l + 8, y0 + 4), f"镜内光流 / 动效强度（归一化 0–100，峰值 {peak_disp}）", fill=TEXT_MUTED, font=font_tiny)
    else:
        draw.text((pad_l + 14, y0 + 38), "（无镜内动效 / 光流曲线数据）", fill=TEXT_MUTED, font=font_small)

    # Track 4: Speech rate (Tool Measured)
    y0, y1 = tracks[3][0], tracks[3][1]
    sp_curve = _normalize_curve(rhythm_tracks_v2.get("speech_rate_curve"), duration)
    sp_vals = [v for _, v in sp_curve if v is not None]
    if any(v > 0.0 for v in sp_vals):
        sp_max = max(sp_vals + [200.0]) * 1.15
        sp_pts = [(x_at(t), round(y1 - 8 - (v / sp_max) * (y1 - y0 - 26))) for t, v in sp_curve if v is not None]
        _draw_area_curve(draw, sp_pts, y1 - 2, fill_color="#064e3b", line_color=TOOL_EMERALD, width=2)
        non_zero = [v for v in sp_vals if v > 20.0]
        if non_zero:
            mean_sp = round(sum(non_zero) / len(non_zero))
            my = round(y1 - 8 - (mean_sp / sp_max) * (y1 - y0 - 26))
            draw.line([(pad_l, my), (pad_l + plot_w, my)], fill="#059669", width=1)
            draw.text((pad_l + plot_w - 96, my - 13), f"均值 {mean_sp}字/分", fill="#6ee7b7", font=font_tiny)
        draw.text((pad_l + 8, y0 + 4), f"口播语速曲线（峰值 {round(max(sp_vals))} 字/分）", fill=TEXT_MUTED, font=font_tiny)
    else:
        draw.text((pad_l + 14, y0 + 38), "（无人声 / 纯配乐画面推进）", fill=TEXT_MUTED, font=font_small)

    # Track 5: Prosody F0 pitch curve (Tool Measured; gracefully handles null/unvoiced)
    y0, y1 = tracks[4][0], tracks[4][1]
    f0_curve = _normalize_curve(rhythm_tracks_v2.get("prosody_pitch_curve"), duration, allow_none=True)
    valid_f0 = [v for _, v in f0_curve if v is not None and v > 0.0]
    if valid_f0:
        f0_lo = max(40.0, min(valid_f0) - 18.0)
        f0_hi = max(f0_lo + 40.0, max(valid_f0) + 18.0)
        span_f0 = f0_hi - f0_lo
        run_pts: list[tuple[int, int]] = []
        for t, v in f0_curve:
            if v is not None and v > 0.0:
                norm = max(0.0, min(1.0, (v - f0_lo) / span_f0))
                run_pts.append((x_at(t), round(y1 - 8 - norm * (y1 - y0 - 26))))
            else:
                if len(run_pts) >= 2:
                    draw.line(run_pts, fill=TOOL_MINT, width=2)
                elif len(run_pts) == 1:
                    rx, ry = run_pts[0]
                    draw.ellipse([rx - 2, ry - 2, rx + 2, ry + 2], fill=TOOL_MINT)
                run_pts = []
        if len(run_pts) >= 2:
            draw.line(run_pts, fill=TOOL_MINT, width=2)
        elif len(run_pts) == 1:
            rx, ry = run_pts[0]
            draw.ellipse([rx - 2, ry - 2, rx + 2, ry + 2], fill=TOOL_MINT)
        for ref_hz in (round(f0_lo + span_f0 * 0.25), round(f0_lo + span_f0 * 0.75)):
            ry = round(y1 - 8 - ((ref_hz - f0_lo) / span_f0) * (y1 - y0 - 26))
            draw.line([(pad_l, ry), (pad_l + plot_w, ry)], fill=GRID_LINE, width=1)
            draw.text((pad_l + plot_w - 58, ry - 12), f"{ref_hz}Hz", fill="#6ee7b7", font=font_tiny)
        med_hz = round(sorted(valid_f0)[len(valid_f0) // 2])
        draw.text((pad_l + 8, y0 + 4), f"人声基频 F0 走势（中位 {med_hz} Hz，范围 {round(min(valid_f0))}–{round(max(valid_f0))} Hz）", fill=TEXT_MUTED, font=font_tiny)
    else:
        draw.text((pad_l + 14, y0 + 38), "无人声 / 无基频（F0 未检出）", fill=TEXT_MUTED, font=font_small)

    # Track 6: Pauses (Tool Measured — strictly cool cyan/sky palette, below header strip y0+22)
    y0, y1 = tracks[5][0], tracks[5][1]
    pauses = [p for p in (rhythm_tracks_v2.get("pauses") or []) if isinstance(p, dict)]
    strong_cnt = 0
    for p in pauses:
        px_p = x_at(_safe_float(p.get("end") if p.get("end") is not None else p.get("t")))
        dur_p = _safe_float(p.get("dur"))
        if dur_p >= 0.8 or p.get("strong"):
            strong_cnt += 1
            draw.line([(px_p, y0 + 26), (px_p, y1 - 6)], fill=TOOL_BRIGHT_CYAN, width=3)
            draw.ellipse([px_p - 4, y0 + 22, px_p + 4, y0 + 30], fill="#e0f2fe")
        else:
            draw.line([(px_p, y0 + 34), (px_p, y1 - 8)], fill="#0284c7", width=2)
    draw.text((pad_l + 8, y0 + 4), f"细蓝线 ≥0.4s ({len(pauses)}处) | 亮青圆点 ≥0.8s 强停顿 ({strong_cnt}处)", fill=TEXT_MUTED, font=font_tiny)

    # Track 7: Audio energy envelope (Tool Measured)
    y0, y1 = tracks[6][0], tracks[6][1]
    en_curve = _normalize_curve(rhythm_tracks_v2.get("audio_energy_curve"), duration)
    en_vals = [v for _, v in en_curve if v is not None]
    if en_vals:
        lo_db, hi_db = compute_energy_scale(en_vals)
        span_db = max(1e-6, hi_db - lo_db)
        en_pts = [
            (x_at(t), round(y1 - 8 - max(0.0, min(1.0, (v - lo_db) / span_db)) * (y1 - y0 - 26)))
            for t, v in en_curve
            if v is not None
        ]
        _draw_area_curve(draw, en_pts, y1 - 2, fill_color="#172554", line_color=TOOL_SKY, width=2)
        for frac in (0.2, 0.8):
            ref_db = round(lo_db + span_db * frac)
            ry = round(y1 - 8 - frac * (y1 - y0 - 26))
            draw.line([(pad_l, ry), (pad_l + plot_w, ry)], fill=GRID_LINE, width=1)
            sign = "+" if ref_db > 0 else ""
            draw.text((pad_l + plot_w - 58, ry - 12), f"{sign}{ref_db}dB", fill="#93c5fd", font=font_tiny)
        draw.text((pad_l + 8, y0 + 4), f"音频响度 / 能量包络（动态区间 {lo_db:.0f} ~ {hi_db:.0f} dB）", fill=TEXT_MUTED, font=font_tiny)
    else:
        draw.text((pad_l + 14, y0 + 38), "（无音频能量包络数据）", fill=TEXT_MUTED, font=font_small)

    # Track 8: Music segments, beat ticks & section changes (Tool Measured — strictly below header y0+22)
    y0, y1 = tracks[7][0], tracks[7][1]
    m_segs = _normalize_music_segments(rhythm_tracks_v2.get("music_segments"))
    beats = [_safe_float(b) for b in (rhythm_tracks_v2.get("beats") or [])]
    sec_changes = [_safe_float(s) for s in (rhythm_tracks_v2.get("music_section_changes") or [])]
    for a, b in m_segs:
        x0, x1 = x_at(a), max(x_at(a) + 3, x_at(b))
        draw.rectangle([x0, y0 + 32, x1, y1 - 8], fill="#3730a3")
    for bt in beats:
        bx = x_at(bt)
        draw.line([(bx, y0 + 32), (bx, y1 - 8)], fill="#6366f1", width=1)
    for sc in sec_changes:
        sx = x_at(sc)
        draw.line([(sx, y0 + 26), (sx, y1 - 6)], fill="#a5b4fc", width=2)
        draw.polygon([(sx, y0 + 22), (sx + 4, y0 + 26), (sx, y0 + 30), (sx - 4, y0 + 26)], fill="#c7d2fe")
    if m_segs or beats:
        draw.text(
            (pad_l + 8, y0 + 4),
            f"靛蓝带=配乐 ({len(m_segs)}段) | 细竖线=节拍 ({len(beats)}拍) | 亮靛菱线=配乐换段 ({len(sec_changes)}处)",
            fill=TEXT_MUTED,
            font=font_tiny,
        )
    else:
        draw.text((pad_l + 14, y0 + 30), "（无明显配乐段 / 节拍）", fill=TEXT_MUTED, font=font_small)

    # Track 9: SFX events + new screen text density (Tool Measured — strictly below header y0+22)
    y0, y1 = tracks[8][0], tracks[8][1]
    tx_curve = _normalize_curve(rhythm_tracks_v2.get("text_density_curve"), duration)
    tx_vals = [v for _, v in tx_curve if v is not None]
    tx_max = max(tx_vals + [10.0]) * 1.18
    tx_pts = [(x_at(t), round(y1 - 8 - (v / tx_max) * (y1 - y0 - 44))) for t, v in tx_curve if v is not None]
    _draw_area_curve(draw, tx_pts, y1 - 2, fill_color="#0f3d3b", line_color=TOOL_TEAL, width=2)
    sfx_ts = _normalize_sfx_times(rhythm_tracks_v2.get("sfx_events"))
    for st in sfx_ts:
        sx = x_at(st)
        draw.line([(sx, y0 + 24), (sx, y0 + 38)], fill="#67e8f9", width=2)
        draw.ellipse([sx - 2, y0 + 22, sx + 2, y0 + 26], fill="#ecfeff")
    draw.text(
        (pad_l + 8, y0 + 4),
        f"顶亮青钉=音效点 ({len(sfx_ts)}处) | 底部青绿曲线=新屏幕文字密度 (峰值 {round(max(tx_vals, default=0.0))} 条/分)",
        fill=TEXT_MUTED,
        font=font_tiny,
    )

    # Track 10: Dual sub-lanes — Top = Highlights ▲ (Tool Measured), Bottom = Rehooks ◆ (Agent Judgment)
    y0, y1 = tracks[9][0], tracks[9][1]
    ymid = (y0 + y1) // 2
    draw.line([(pad_l, ymid), (pad_l + plot_w, ymid)], fill="#2a3950", width=1)

    # Sub-lane 10A: Highlight Peaks ▲ (Tool Measured, cyan)
    draw.text((pad_l + 8, y0 + 4), f"▲ 〔工具测量〕多模态高光峰值（共 {len(pks)} 处）", fill="#67e8f9", font=font_tiny)
    if pks:
        last_right_pk = [-999, -999]
        for idx_p, pk in enumerate(pks):
            rx = x_at(pk["t"])
            lbl = f"{pk['time_label']} {_short(pk['label'], 10)}"
            lw = int(draw.textlength(lbl, font=font_tiny))
            chosen_row = _pick_non_overlapping_row(rx, lw, pad_l, pad_l + plot_w, last_right_pk, idx_p % 2)
            cy = y0 + 36 if (chosen_row if chosen_row is not None else idx_p % 2) == 0 else y0 + 66
            draw.polygon([(rx, cy - 7), (rx + 6, cy + 5), (rx - 6, cy + 5)], fill=TOOL_BRIGHT_CYAN, outline="#ecfeff")
            if chosen_row is not None:
                tx_pos = _place_label_x(rx, lw, pad_l, pad_l + plot_w, last_right_pk[chosen_row])
                if tx_pos is not None:
                    draw.text((tx_pos, cy - 7), lbl, fill="#cffafe", font=font_tiny)
                    last_right_pk[chosen_row] = tx_pos + lw
    else:
        draw.text((pad_l + 14, y0 + 38), "（无显著多模态高光峰值）", fill=TEXT_MUTED, font=font_small)

    # Sub-lane 10B: Rehooks / Twists ◆ (Agent Judgment, amber/rose)
    draw.text((pad_l + 8, ymid + 4), f"◆ 〔Agent 判断〕反转与再钩点（共 {len(rhs)} 处）", fill=AGENT_ROSE_SOFT, font=font_tiny)
    if rhs:
        last_right_rh = [-999, -999]
        for idx_r, rh in enumerate(rhs):
            rx = x_at(rh["t"])
            lbl = f"{rh['time_label']} {rh['type']}"
            lw = int(draw.textlength(lbl, font=font_tiny))
            chosen_row = _pick_non_overlapping_row(rx, lw, pad_l, pad_l + plot_w, last_right_rh, idx_r % 2)
            cy = ymid + 36 if (chosen_row if chosen_row is not None else idx_r % 2) == 0 else ymid + 66
            rc = AGENT_AMBER if idx_r % 2 == 1 else AGENT_ROSE
            draw.polygon([(rx, cy - 6), (rx + 6, cy), (rx, cy + 6), (rx - 6, cy)], fill=rc, outline="#fff1f2")
            if chosen_row is not None:
                tx_pos = _place_label_x(rx, lw, pad_l, pad_l + plot_w, last_right_rh[chosen_row])
                if tx_pos is not None:
                    draw.text((tx_pos, cy - 7), lbl, fill="#fecdd3", font=font_tiny)
                    last_right_rh[chosen_row] = tx_pos + lw
    else:
        draw.text((pad_l + 14, ymid + 38), "（待 Agent 在 review_contract.json 中标注反转/再钩点）", fill=TEXT_MUTED, font=font_small)

    # Bottom shared time axis
    axis_y = tracks[-1][1] + 8
    draw.line([(pad_l, axis_y), (pad_l + plot_w, axis_y)], fill="#64748b", width=1)
    last_tick_right = -999
    for t_val, tx in tick_positions:
        draw.line([(tx, axis_y), (tx, axis_y + 6)], fill=TEXT_MUTED, width=1)
        t_lbl = format_mmss(t_val)
        tw = int(draw.textlength(t_lbl, font=font_sub))
        lx = max(pad_l, min(pad_l + plot_w - tw, tx - tw // 2))
        if lx >= last_tick_right + 8:
            draw.text((lx, axis_y + 10), t_lbl, fill=TEXT_SECONDARY, font=font_sub)
            last_tick_right = lx + tw
    end_lbl = f"全片结束 {format_mmss(duration)}"
    ew = int(draw.textlength(end_lbl, font=font_tiny))
    draw.text((pad_l + plot_w - ew, axis_y + 34), end_lbl, fill=TEXT_MUTED, font=font_tiny)

    img.save(out_path)
    return out_path


def _place_label_x(
    anchor_x: int,
    label_w: int,
    min_x: int,
    max_x: int,
    prev_right: int,
) -> int | None:
    if anchor_x + 9 + label_w <= max_x - 4 and anchor_x + 9 >= prev_right + 8:
        return anchor_x + 9
    left_x = anchor_x - label_w - 9
    if left_x >= max(min_x + 4, prev_right + 8):
        return left_x
    return None


def _pick_non_overlapping_row(
    anchor_x: int,
    label_w: int,
    min_x: int,
    max_x: int,
    last_right: list[int],
    preferred: int,
) -> int | None:
    for r in (preferred, 1 - preferred):
        if _place_label_x(anchor_x, label_w, min_x, max_x, last_right[r]) is not None:
            return r
    return None


# ---------------------------------------------------------------------------
# Export 2: 1-Page Executive Overview Atlas PNG (1800 x 1120)
# ---------------------------------------------------------------------------
def render_overview_atlas_png(
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
    out_path: Path,
    *,
    font_path: Path | None = None,
) -> Path:
    """Render a 1800x1120 1-page executive visual infographic PNG for rapid Product Manager review."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_font = _resolve_font(font_path)

    tracks_v2 = performance_timeline.get("rhythm_tracks_v2") or {}
    duration = _extract_duration(run_envelope, tracks_v2)
    title = str(run_envelope.get("title") or run_envelope.get("run_id") or "参考视频").strip()
    src_w, src_h = _parse_resolution(run_envelope)
    shots = list(performance_timeline.get("shot_performances") or [])
    audio_prov = assets_manifest.get("audio_provenance") or {}
    aj = _extract_agent_judgment(structure_blueprint)
    review_applied = bool(aj.get("review_applied"))

    segs = _normalize_segments(list(aj.get("segments") or []), duration)
    pks = _normalize_highlights(list(structure_blueprint.get("highlight_peaks") or []))
    rhs = _normalize_rehooks(list(aj.get("rehooks") or []), is_candidate=False)
    templates = _extract_templates(assets_manifest, duration)
    bom = _extract_bom_counts(assets_manifest, performance_timeline)
    av_rows = _normalize_av_associations(performance_timeline.get("av_associations"))
    transitions = _extract_transitions(performance_timeline)
    four_cards = _extract_four_cards(run_envelope, performance_timeline, structure_blueprint)
    top3_rules, rules_tag = _extract_top3_rules(structure_blueprint, performance_timeline, assets_manifest, duration)

    w, h = 1800, 1120
    img = Image.new("RGB", (w, h), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    font_h1 = load_font(resolved_font, 26)
    font_h2 = load_font(resolved_font, 17)
    font_md = load_font(resolved_font, 14)
    font_rule = load_font(resolved_font, 13)
    font_sm = load_font(resolved_font, 12)
    font_xs = load_font(resolved_font, 11)
    font_kpi = load_font(resolved_font, 20)

    # ---------------- Header (y: 16..106) ----------------
    draw.text((36, 18), _fit_text(draw, f"视频拆解总览图谱｜{title}", font_h1, 860), fill=TEXT_PRIMARY, font=font_h1)
    draw.text((36, 54), "10秒看懂：结构张力流 · 视觉资产模板 · 视听对齐实证 · 3条核心可抄规律", fill=TEXT_MUTED, font=font_md)

    # KPI pills on header right
    res_txt = f"{src_w}×{src_h}" if src_w > 0 and src_h > 0 else "分辨率未知"
    bpm_v = _extract_tempo_bpm(assets_manifest, performance_timeline)
    bpm_txt = f"{round(bpm_v)} BPM" if bpm_v and bpm_v > 0 else "无稳BPM"
    bgm_pct = _safe_opt_float(audio_prov.get("music_ratio_pct"))
    if bgm_pct is None:
        m_segs = _normalize_music_segments(tracks_v2.get("music_segments"))
        bgm_pct = round(sum(b - a for a, b in m_segs) / max(1.0, duration) * 100.0, 0)
    kpi_items = [
        (res_txt, "#0c2638", "#7dd3fc", "#0369a1"),
        (f"时长 {format_mmss(duration)}", "#0c2638", "#7dd3fc", "#0369a1"),
        (f"{len(shots)} 镜", "#0b2e26", "#6ee7b7", "#047857"),
        (bpm_txt, "#1e1b4b", "#c7d2fe", "#4338ca"),
        (f"BGM {round(bgm_pct)}%", "#1e1b4b", "#c7d2fe", "#4338ca"),
        (
            "Agent 已复核" if review_applied else "仅工具测量(待复核)",
            "#3a2509" if not review_applied else "#064e3b",
            "#fde68a" if not review_applied else "#6ee7b7",
            AGENT_AMBER if not review_applied else TOOL_EMERALD,
        ),
    ]
    # Measure total width to right-align cleanly
    pill_widths = [int(draw.textlength(t, font=font_sm)) + 20 for t, _, _, _ in kpi_items]
    cur_x = w - 36 - (sum(pill_widths) + 10 * (len(pill_widths) - 1))
    for text_p, bg_p, fg_p, bd_p in kpi_items:
        cur_x = _draw_pill(draw, cur_x, 22, text_p, font_sm, bg=bg_p, fg=fg_p, border=bd_p) + 10

    # Legend pills on header right row 2
    lx = w - 36 - 442
    lx = _draw_pill(draw, lx, 62, "■ 〔工具测量〕青 / 绿 / 靛", font_xs, bg="#0c2638", fg="#7dd3fc", border="#0284c7") + 10
    _draw_pill(draw, lx, 62, "■ 〔Agent 判断〕琥珀 / 玫瑰", font_xs, bg="#361914", fg="#fda4af", border="#be123c")

    # ---------------- Band 1: Structure & Tension Flow (y: 112..496) ----------------
    b1_x0, b1_y0, b1_x1, b1_y1 = 36, 112, 1764, 496
    draw.rounded_rectangle([b1_x0, b1_y0, b1_x1, b1_y1], radius=14, fill=CARD_BG, outline=CARD_BORDER, width=1)
    draw.text((b1_x0 + 20, b1_y0 + 14), "① 结构流图与视听张力曲线", fill=TEXT_PRIMARY, font=font_h2)
    tx_b = _draw_pill(draw, b1_x0 + 248, b1_y0 + 14, "Agent判断: 结构段 / 反转◆", font_xs, bg="#361914", fg="#fde68a", border=AGENT_AMBER) + 8
    tx_b = _draw_pill(draw, tx_b, b1_y0 + 14, "工具测量: 画面+语速张力 / 高光▲", font_xs, bg="#0c2638", fg="#7dd3fc", border=TOOL_CYAN) + 12

    skeleton = str(aj.get("structure_skeleton") or "").strip()
    if skeleton:
        avail_sk = b1_x1 - 24 - tx_b
        if avail_sk > 120:
            draw.text((tx_b + 8, b1_y0 + 18), _fit_text(draw, f"骨架: {skeleton}", font_sm, avail_sk - 8), fill="#fde68a", font=font_sm)

    # Proportional Structure Flow Graph (y: 164..242)
    fl_x0, fl_x1 = b1_x0 + 24, b1_x1 - 24
    fl_w = fl_x1 - fl_x0
    seg_y0, seg_y1 = b1_y0 + 52, b1_y0 + 126

    def fx(t: float) -> int:
        return round(fl_x0 + (max(0.0, min(duration, t)) / duration) * fl_w)

    if segs:
        for idx, seg in enumerate(segs):
            sx0 = fx(seg["start_s"])
            sx1 = max(sx0 + 6, fx(seg["end_s"]))
            gap = 4 if idx < len(segs) - 1 and (sx1 - sx0) > 16 else 1
            draw.rounded_rectangle(
                [sx0, seg_y0, sx1 - gap, seg_y1],
                radius=8,
                fill=_SEG_FILLS[idx % len(_SEG_FILLS)],
                outline="#475569",
                width=1,
            )
            draw.rectangle([sx0 + 4, seg_y0 + 1, sx1 - gap - 4, seg_y0 + 4], fill=AGENT_AMBER)
            sw = sx1 - sx0 - gap
            if sw >= 100:
                draw.text((sx0 + 8, seg_y0 + 12), _fit_text(draw, seg["title"], font_md, sw - 16), fill=TEXT_PRIMARY, font=font_md)
                draw.text(
                    (sx0 + 8, seg_y0 + 38),
                    _fit_text(draw, f"{seg['time_range']} · {seg['share_label']}", font_xs, sw - 16),
                    fill=TEXT_SECONDARY,
                    font=font_xs,
                )
            elif sw >= 44:
                draw.text((sx0 + 5, seg_y0 + 14), _fit_text(draw, seg["title"], font_xs, sw - 10), fill=TEXT_PRIMARY, font=font_xs)
                draw.text((sx0 + 5, seg_y0 + 38), seg["share_label"], fill=TEXT_SECONDARY, font=font_xs)
            elif sw >= 20:
                draw.text((sx0 + 4, seg_y0 + 22), f"#{seg['index']}", fill=TEXT_PRIMARY, font=font_xs)
            # Subtle transition badge between blocks
            if idx < len(segs) - 1 and sw >= 28:
                bx = sx1 - 2
                by = (seg_y0 + seg_y1) // 2
                draw.ellipse([bx - 8, by - 8, bx + 8, by + 8], fill="#1e293b", outline=AGENT_AMBER, width=1)
                draw.text((bx - 4, by - 7), "›", fill=AGENT_AMBER, font=font_sm)
    else:
        draw.rounded_rectangle([fl_x0, seg_y0, fl_x1, seg_y1], radius=8, fill="#131c2e", outline="#334155", width=1)
        draw.text((fl_x0 + 18, seg_y0 + 26), "待 Agent 复核分段（下方为工具实测画面+口播张力曲线、候选换段与高光峰值）", fill=TEXT_MUTED, font=font_md)
        for cand in list(structure_blueprint.get("boundary_candidates") or [])[:12]:
            cx = fx(_safe_float(cand.get("t")))
            draw.line([(cx, seg_y0 + 6), (cx, seg_y1 - 6)], fill="#475569", width=1)

    # Tension Curve Canvas (y: 250..374)
    cv_y0, cv_y1 = b1_y0 + 138, b1_y0 + 262
    draw.rectangle([fl_x0, cv_y0, fl_x1, cv_y1], fill="#0c1322", outline="#1e293b", width=1)
    for seg in segs:
        sx = fx(seg["start_s"])
        if sx > fl_x0 + 2:
            draw.line([(sx, cv_y0), (sx, cv_y1)], fill="#263449", width=1)

    vis_curve = _normalize_curve(tracks_v2.get("visual_change_curve"), duration)
    sp_curve = _normalize_curve(tracks_v2.get("speech_rate_curve"), duration)
    vis_max = max([v for _, v in vis_curve if v is not None] + [20.0]) * 1.15
    sp_max = max([v for _, v in sp_curve if v is not None] + [180.0]) * 1.15

    v_pts = [(fx(t), round(cv_y1 - 8 - (v / vis_max) * (cv_y1 - cv_y0 - 32))) for t, v in vis_curve if v is not None]
    _draw_area_curve(draw, v_pts, cv_y1 - 2, fill_color="#0b2d47", line_color=TOOL_CYAN, width=2)
    if any(v > 0.0 for _, v in sp_curve if v is not None):
        s_pts = [(fx(t), round(cv_y1 - 8 - (v / sp_max) * (cv_y1 - cv_y0 - 32))) for t, v in sp_curve if v is not None]
        if len(s_pts) >= 2:
            draw.line(s_pts, fill=TOOL_EMERALD, width=2)

    # Pin Highlight ▲ and Rehook ◆ directly on the tension timeline (below legend strip cv_y0+20)
    for pk in pks[:10]:
        px_k = fx(pk["t"])
        draw.line([(px_k, cv_y0 + 30), (px_k, cv_y1 - 4)], fill="#164e63", width=1)
        draw.polygon([(px_k, cv_y0 + 20), (px_k + 6, cv_y0 + 30), (px_k - 6, cv_y0 + 30)], fill=TOOL_BRIGHT_CYAN, outline="#ecfeff")
    for rh in rhs[:12]:
        rx_k = fx(rh["t"])
        draw.line([(rx_k, cv_y0 + 22), (rx_k, cv_y1 - 4)], fill="#4c1d24", width=1)
        draw.polygon([(rx_k, cv_y1 - 18), (rx_k + 6, cv_y1 - 11), (rx_k, cv_y1 - 4), (rx_k - 6, cv_y1 - 11)], fill=AGENT_ROSE, outline="#fff1f2")

    draw.text((fl_x0 + 10, cv_y0 + 4), "青面=画面变化张力 | 绿线=口播语速张力 | ▲=工具高光峰值 | ◆=Agent反转再钩", fill=TEXT_MUTED, font=font_xs)

    # 4 Pinned Callout Cards at bottom of Band 1 (y: 386..482)
    c_y0, c_y1 = b1_y0 + 274, b1_y1 - 14
    card_gap = 14
    c_w = (fl_w - card_gap * 3) // 4
    for idx_c, key in enumerate(("hook", "peak", "twist", "ending")):
        card = four_cards[key]
        cx0 = fl_x0 + idx_c * (c_w + card_gap)
        cx1 = cx0 + c_w
        is_ag = card["source_kind"] == "agent"
        accent = AGENT_ROSE if key == "twist" and is_ag else (AGENT_AMBER if is_ag else TOOL_CYAN)
        draw.rounded_rectangle([cx0, c_y0, cx1, c_y1], radius=10, fill="#0e1627", outline="#24344d", width=1)
        draw.rectangle([cx0 + 1, c_y0 + 10, cx0 + 4, c_y1 - 10], fill=accent)
        draw.text((cx0 + 14, c_y0 + 10), f"{card['title']}  {card['timing']}", fill=accent, font=font_sm)
        badge_w = int(draw.textlength(card["badge"], font=font_xs)) + 14
        _draw_pill(
            draw,
            cx1 - badge_w - 10,
            c_y0 + 8,
            card["badge"],
            font_xs,
            bg="#361914" if is_ag else "#0c2638",
            fg="#fde68a" if is_ag else "#7dd3fc",
            border=accent,
            pad_x=7,
            pad_y=2,
            radius=6,
        )
        draw.text((cx0 + 14, c_y0 + 36), _fit_text(draw, card["headline"], font_md, c_w - 24), fill=TEXT_PRIMARY, font=font_md)
        draw.text((cx0 + 14, c_y0 + 62), _fit_text(draw, card["detail"], font_xs, c_w - 24), fill=TEXT_MUTED, font=font_xs)

    # ---------------- Band 2 Left: Asset & Template Donut + BOM (y: 510..948) ----------------
    l_x0, l_y0, l_x1, l_y1 = 36, 510, 886, 948
    draw.rounded_rectangle([l_x0, l_y0, l_x1, l_y1], radius=14, fill=CARD_BG, outline=CARD_BORDER, width=1)
    draw.text((l_x0 + 20, l_y0 + 14), "② 视觉模板与资产构成", fill=TEXT_PRIMARY, font=font_h2)
    _draw_pill(draw, l_x0 + 214, l_y0 + 14, "工具测量 · 聚类资产BOM", font_xs, bg="#0c2638", fg="#7dd3fc", border=TOOL_CYAN)

    # Donut chart on left half of Band 2 Left
    dcx, dcy = l_x0 + 146, l_y0 + 184
    r_out, r_in = 100, 58
    top5 = templates[:5]
    total_tpl_dur = sum(t["total_duration_s"] for t in templates)
    if top5 and sum(t["total_duration_s"] for t in top5) > 0.0:
        other_dur = max(0.0, duration - sum(t["total_duration_s"] for t in top5))
        slices: list[tuple[float, str]] = [
            (t["total_duration_s"], _TPL_COLORS[i % (len(_TPL_COLORS) - 1)]) for i, t in enumerate(top5)
        ]
        if other_dur > 0.1:
            slices.append((other_dur, "#334155"))
        total_s = max(1e-6, sum(v for v, _ in slices))
        angle = -90.0
        for val, col in slices:
            sweep = (val / total_s) * 360.0
            if sweep >= 0.5:
                draw.pieslice([dcx - r_out, dcy - r_out, dcx + r_out, dcy + r_out], angle, angle + sweep, fill=col, outline=CARD_BG)
            angle += sweep
    else:
        draw.ellipse([dcx - r_out, dcy - r_out, dcx + r_out, dcy + r_out], fill="#1e293b", outline="#334155", width=2)
    draw.ellipse([dcx - r_in, dcy - r_in, dcx + r_in, dcy + r_in], fill=CARD_BG, outline="#1f2e45", width=2)
    cov_pct = min(100, round((total_tpl_dur / max(1.0, duration)) * 100.0)) if total_tpl_dur > 0 else 0
    c_top = f"{len(templates)} 模板"
    c_bot = f"覆盖 {cov_pct}%"
    draw.text((dcx - int(draw.textlength(c_top, font=font_h2)) // 2, dcy - 20), c_top, fill=TEXT_PRIMARY, font=font_h2)
    draw.text((dcx - int(draw.textlength(c_bot, font=font_xs)) // 2, dcy + 6), c_bot, fill=TEXT_MUTED, font=font_xs)

    # Template legend list on right half of Band 2 Left
    leg_x = l_x0 + 280
    leg_y = l_y0 + 68
    if top5:
        for i, tpl in enumerate(top5):
            ry = leg_y + i * 46
            col = _TPL_COLORS[i % (len(_TPL_COLORS) - 1)]
            draw.rounded_rectangle([leg_x, ry + 4, leg_x + 12, ry + 26], radius=3, fill=col)
            alias_t = tpl["display_alias"]
            title_t = alias_t if alias_t.startswith(tpl["short_id"]) else f"{tpl['short_id']} {alias_t}"
            draw.text((leg_x + 20, ry + 1), _fit_text(draw, title_t, font_md, 360), fill=TEXT_PRIMARY, font=font_md)
            meta_t = f"{tpl['occurrence_count']}次 · {tpl['total_duration_s']}s ({tpl['share_pct']}%) · {tpl['production_label'] or '未标类'}"
            draw.text((leg_x + 20, ry + 22), _fit_text(draw, meta_t, font_xs, 510), fill=TEXT_MUTED, font=font_xs)
            # Dominant palette dots
            for pi, hx in enumerate(tpl["palette"][:4]):
                px_dot = l_x1 - 24 - (3 - pi) * 18
                draw.ellipse([px_dot - 6, ry + 8, px_dot + 6, ry + 20], fill=hx, outline="#475569")
    else:
        draw.text((leg_x, leg_y + 40), "（未检出重复视觉模板簇）", fill=TEXT_MUTED, font=font_md)

    # Bottom BOM counters strip inside Band 2 Left
    bom_y0, bom_y1 = l_y1 - 98, l_y1 - 14
    bom_items = [
        ("视觉模板", bom["templates"], TOOL_CYAN),
        ("嵌入资产", bom["embedded"], TOOL_EMERALD),
        ("贴纸/HUD", bom["stickers"], TOOL_INDIGO),
        ("音效母题", bom["sfx_motifs"], TOOL_BRIGHT_CYAN),
        ("追踪字效", bom["tracked_text"], TOOL_TEAL),
    ]
    bw_gap = 10
    bw = (l_x1 - l_x0 - 40 - bw_gap * 4) // 5
    for idx_b, (blbl, bval, bcol) in enumerate(bom_items):
        bx0 = l_x0 + 20 + idx_b * (bw + bw_gap)
        draw.rounded_rectangle([bx0, bom_y0, bx0 + bw, bom_y1], radius=10, fill="#0e1627", outline="#22324a", width=1)
        val_s = str(bval)
        draw.text((bx0 + (bw - int(draw.textlength(val_s, font=font_kpi))) // 2, bom_y0 + 14), val_s, fill=bcol, font=font_kpi)
        draw.text((bx0 + (bw - int(draw.textlength(blbl, font=font_xs))) // 2, bom_y0 + 52), blbl, fill=TEXT_MUTED, font=font_xs)

    # ---------------- Band 2 Right: AV Association Diverging Bars + Transitions (y: 510..948) ----------------
    r_x0, r_y0, r_x1, r_y1 = 914, 510, 1764, 948
    draw.rounded_rectangle([r_x0, r_y0, r_x1, r_y1], radius=14, fill=CARD_BG, outline=CARD_BORDER, width=1)
    draw.text((r_x0 + 20, r_y0 + 14), "③ 视听对齐实证 (相对随机基线) & 转场", fill=TEXT_PRIMARY, font=font_h2)
    _draw_pill(draw, r_x0 + 356, r_y0 + 14, "工具测量 · 循环移位基线", font_xs, bg="#0b2e26", fg="#6ee7b7", border=TOOL_EMERALD)
    draw.text((r_x0 + 20, r_y0 + 44), "绿条 = 显著高于随机基线 (可抄卡点规律)   |   灰条 = 接近或低于随机 (无需硬卡)", fill=TEXT_MUTED, font=font_xs)

    bar_top = r_y0 + 74
    bar_bot = r_y1 - 116
    label_x = r_x0 + 20
    plot_bx0 = r_x0 + 206
    plot_bx1 = r_x1 - 156
    zero_x = (plot_bx0 + plot_bx1) // 2
    half_bw = (plot_bx1 - plot_bx0) // 2 - 6

    if av_rows:
        shown_av = av_rows[:6]
        max_abs = max([15.0] + [abs(a["excess_pct"]) for a in shown_av]) * 1.15
        row_h = min(40, max(28, (bar_bot - bar_top) // max(1, len(shown_av))))
        draw.line([(zero_x, bar_top - 4), (zero_x, bar_top + row_h * len(shown_av) + 2)], fill="#475569", width=1)
        draw.text((zero_x - 16, bar_top - 18), "0%基线", fill=TEXT_MUTED, font=font_xs)

        for i, row in enumerate(shown_av):
            ry = bar_top + i * row_h + 4
            draw.text((label_x, ry + 4), _fit_text(draw, row["label_zh"], font_sm, 178), fill=TEXT_SECONDARY, font=font_sm)
            ex = row["excess_pct"]
            bar_px = max(3, round((abs(ex) / max_abs) * half_bw))
            b_col = TOOL_EMERALD if row["statistically_elevated"] else TOOL_NEUTRAL
            if ex >= 0.0:
                draw.rounded_rectangle([zero_x + 1, ry + 4, zero_x + bar_px, ry + row_h - 10], radius=4, fill=b_col)
            else:
                draw.rounded_rectangle([zero_x - bar_px, ry + 4, zero_x - 1, ry + row_h - 10], radius=4, fill="#475569")
            sign = "+" if ex > 0 else ""
            val_txt = f"{sign}{ex:.1f}% (z={row['z_score']:.1f})"
            draw.text((plot_bx1 + 10, ry + 4), val_txt, fill="#6ee7b7" if row["statistically_elevated"] else TEXT_MUTED, font=font_xs)
    else:
        draw.text((r_x0 + 24, bar_top + 60), "（无视听对齐关联实测数据）", fill=TEXT_MUTED, font=font_md)

    # Bottom Transition stacked distribution inside Band 2 Right
    tr_y0 = r_y1 - 98
    draw.line([(r_x0 + 20, tr_y0 - 8), (r_x1 - 20, tr_y0 - 8)], fill=GRID_LINE, width=1)
    draw.text((r_x0 + 20, tr_y0), "转场类型分布〔工具测量〕", fill=TEXT_SECONDARY, font=font_sm)
    bar_x0, bar_x1 = r_x0 + 20, r_x1 - 20
    total_tr = sum(c for _, c in transitions)
    if total_tr > 0:
        cur_tx = bar_x0
        for idx_t, (tname, cnt) in enumerate(transitions[:6]):
            seg_w = max(6, round((cnt / total_tr) * (bar_x1 - bar_x0)))
            end_tx = min(bar_x1, cur_tx + seg_w) if idx_t < len(transitions[:6]) - 1 else bar_x1
            tcol = _TRANSITION_COLORS.get(tname.lower(), _TPL_COLORS[idx_t % len(_TPL_COLORS)])
            draw.rectangle([cur_tx, tr_y0 + 24, end_tx, tr_y0 + 44], fill=tcol, outline=CARD_BG)
            cur_tx = end_tx
        leg_tx = bar_x0
        for idx_t, (tname, cnt) in enumerate(transitions[:5]):
            tcol = _TRANSITION_COLORS.get(tname.lower(), _TPL_COLORS[idx_t % len(_TPL_COLORS)])
            pct = round((cnt / total_tr) * 100)
            txt_l = f"{tname} {cnt} ({pct}%)"
            draw.rectangle([leg_tx, tr_y0 + 56, leg_tx + 10, tr_y0 + 66], fill=tcol)
            draw.text((leg_tx + 14, tr_y0 + 53), txt_l, fill=TEXT_MUTED, font=font_xs)
            leg_tx += int(draw.textlength(txt_l, font=font_xs)) + 30
            if leg_tx > bar_x1 - 80:
                break
    else:
        draw.text((bar_x0, tr_y0 + 30), "（无转场统计数据）", fill=TEXT_MUTED, font=font_sm)

    # ---------------- Band 4: 3 Core Actionable Rules Strip (y: 960..1104, 2-line wrap) ----------------
    b3_x0, b3_y0, b3_x1, b3_y1 = 36, 960, 1764, 1104
    draw.rounded_rectangle([b3_x0, b3_y0, b3_x1, b3_y1], radius=14, fill=CARD_BG, outline=CARD_BORDER, width=1)
    draw.text((b3_x0 + 20, b3_y0 + 12), "④ 3 条最核心可抄规律", fill=TEXT_PRIMARY, font=font_h2)
    is_ag_rule = rules_tag == "Agent判断"
    _draw_pill(
        draw,
        b3_x0 + 216,
        b3_y0 + 12,
        rules_tag,
        font_xs,
        bg="#361914" if is_ag_rule else "#0c2638",
        fg="#fde68a" if is_ag_rule else "#7dd3fc",
        border=AGENT_AMBER if is_ag_rule else TOOL_CYAN,
    )

    chip_y0, chip_y1 = b3_y0 + 44, b3_y1 - 12
    chip_gap = 16
    chip_w = (b3_x1 - b3_x0 - 40 - chip_gap * 2) // 3
    for i, rule_txt in enumerate(top3_rules[:3]):
        cx0 = b3_x0 + 20 + i * (chip_w + chip_gap)
        cx1 = cx0 + chip_w
        accent = AGENT_AMBER if is_ag_rule else TOOL_CYAN
        draw.rounded_rectangle([cx0, chip_y0, cx1, chip_y1], radius=10, fill="#0e1627", outline="#24344d", width=1)
        _draw_pill(
            draw,
            cx0 + 12,
            chip_y0 + 16,
            f"0{i + 1}",
            font_sm,
            bg="#361914" if is_ag_rule else "#0c2638",
            fg=accent,
            border=accent,
            pad_x=8,
            pad_y=3,
            radius=6,
        )
        wrapped = _wrap_text_lines(draw, rule_txt, font_rule, chip_w - 68, max_lines=2)
        if len(wrapped) == 1:
            draw.text((cx0 + 56, chip_y0 + 32), wrapped[0], fill=TEXT_PRIMARY, font=font_rule)
        else:
            for li, line_s in enumerate(wrapped[:2]):
                draw.text((cx0 + 56, chip_y0 + 18 + li * 26), line_s, fill=TEXT_PRIMARY, font=font_rule)

    img.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Export 3: Self-Contained Interactive Dark-Glass HTML5 Atlas + All 3 Outputs
# ---------------------------------------------------------------------------
def _svg_polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _svg_donut_arc(cx: float, cy: float, r_out: float, r_in: float, a0_deg: float, a1_deg: float) -> str:
    if a1_deg - a0_deg >= 359.8:
        a1_deg = a0_deg + 359.5
    rad0 = math.radians(a0_deg)
    rad1 = math.radians(a1_deg)
    large = 1 if (a1_deg - a0_deg) > 180.0 else 0
    x0, y0 = cx + r_out * math.cos(rad0), cy + r_out * math.sin(rad0)
    x1, y1 = cx + r_out * math.cos(rad1), cy + r_out * math.sin(rad1)
    xi1, yi1 = cx + r_in * math.cos(rad1), cy + r_in * math.sin(rad1)
    xi0, yi0 = cx + r_in * math.cos(rad0), cy + r_in * math.sin(rad0)
    return (
        f"M {x0:.1f} {y0:.1f} "
        f"A {r_out:.1f} {r_out:.1f} 0 {large} 1 {x1:.1f} {y1:.1f} "
        f"L {xi1:.1f} {yi1:.1f} "
        f"A {r_in:.1f} {r_in:.1f} 0 {large} 0 {xi0:.1f} {yi0:.1f} Z"
    )


def _build_atlas_html(
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
) -> str:
    """Build self-contained HTML5 + inline SVG + vanilla JS atlas (ZERO CDN, ZERO transcript/shot dump)."""
    tracks_v2 = performance_timeline.get("rhythm_tracks_v2") or {}
    duration = _extract_duration(run_envelope, tracks_v2)
    title = str(run_envelope.get("title") or run_envelope.get("run_id") or "参考视频").strip()
    src_w, src_h = _parse_resolution(run_envelope)
    shots = list(performance_timeline.get("shot_performances") or [])
    cpm = round(max(0, len(shots) - 1) / max(0.05, duration / 60.0), 1) if shots else 0.0
    audio_prov = assets_manifest.get("audio_provenance") or {}
    bpm_v = _extract_tempo_bpm(assets_manifest, performance_timeline)
    bgm_pct = _safe_opt_float(audio_prov.get("music_ratio_pct"))
    if bgm_pct is None:
        m_segs = _normalize_music_segments(tracks_v2.get("music_segments"))
        bgm_pct = round(sum(b - a for a, b in m_segs) / max(1.0, duration) * 100.0, 0)

    aj = _extract_agent_judgment(structure_blueprint)
    review_applied = bool(aj.get("review_applied"))
    skeleton = str(aj.get("structure_skeleton") or "").strip()

    segs = _normalize_segments(list(aj.get("segments") or []), duration)
    pks = _normalize_highlights(list(structure_blueprint.get("highlight_peaks") or []))
    rhs = _normalize_rehooks(list(aj.get("rehooks") or []), is_candidate=False)
    templates = _extract_templates(assets_manifest, duration)
    bom = _extract_bom_counts(assets_manifest, performance_timeline)
    av_rows = _normalize_av_associations(performance_timeline.get("av_associations"))
    transitions = _extract_transitions(performance_timeline)
    four_cards = _extract_four_cards(run_envelope, performance_timeline, structure_blueprint)
    top3_rules, rules_tag = _extract_top3_rules(structure_blueprint, performance_timeline, assets_manifest, duration)

    # Compact downsampled curves for interactive sparkline explorer (pure numbers — zero transcript!)
    vis_c = _normalize_curve(tracks_v2.get("visual_change_curve"), duration)
    mot_c = _normalize_curve(tracks_v2.get("motion_intensity_curve"), duration)
    sp_c = _normalize_curve(tracks_v2.get("speech_rate_curve"), duration)
    f0_c = _normalize_curve(tracks_v2.get("prosody_pitch_curve"), duration, allow_none=True)
    en_c = _normalize_curve(tracks_v2.get("audio_energy_curve"), duration)

    # 1) Pre-rendered Inline SVG: Structure & Story Arc Flow Map
    arc_w, arc_h = 1200.0, 210.0
    pad_x = 18.0
    plot_w = arc_w - pad_x * 2

    def ax(t: float) -> float:
        return pad_x + (max(0.0, min(duration, t)) / duration) * plot_w

    arc_parts: list[str] = [
        f'<svg id="arc-svg" viewBox="0 0 {arc_w:.0f} {arc_h:.0f}" class="svg-responsive" role="img" aria-label="结构与张力流图">'
    ]
    # Segment blocks
    if segs:
        for i, seg in enumerate(segs):
            x0, x1 = ax(seg["start_s"]), max(ax(seg["start_s"]) + 4.0, ax(seg["end_s"]))
            sw = max(2.0, x1 - x0 - 4.0)
            col = _SEG_FILLS[i % len(_SEG_FILLS)]
            lbl = html.escape(_short(seg["title"], max(2, int(sw // 14))))
            arc_parts.append(
                f'<g class="seg-node" data-seg-idx="{i}" tabindex="0">'
                f'<rect x="{x0:.1f}" y="12" width="{sw:.1f}" height="60" rx="8" fill="{col}" stroke="#475569" stroke-width="1"/>'
                f'<rect x="{x0 + 3:.1f}" y="12" width="{max(1.0, sw - 6):.1f}" height="3" rx="1.5" fill="{AGENT_AMBER}"/>'
                + (
                    f'<text x="{x0 + 8:.1f}" y="38" fill="{TEXT_PRIMARY}" font-size="13" font-weight="600">{lbl}</text>'
                    f'<text x="{x0 + 8:.1f}" y="58" fill="{TEXT_SECONDARY}" font-size="11">{html.escape(seg["time_range"])} · {html.escape(seg["share_label"])}</text>'
                    if sw >= 82
                    else (
                        f'<text x="{x0 + 5:.1f}" y="46" fill="{TEXT_PRIMARY}" font-size="11">#{seg["index"]}</text>'
                        if sw >= 24
                        else ""
                    )
                )
                + "</g>"
            )
    else:
        arc_parts.append(
            f'<rect x="{pad_x:.1f}" y="12" width="{plot_w:.1f}" height="60" rx="8" fill="#131c2e" stroke="#334155" stroke-dasharray="5 4"/>'
            f'<text x="{pad_x + 16:.1f}" y="47" fill="{TEXT_MUTED}" font-size="13">待 Agent 复核分段（点击下方 ▲ 高光峰值查看实测张力节点）</text>'
        )

    # Tension area under segments
    arc_parts.append(f'<rect x="{pad_x:.1f}" y="84" width="{plot_w:.1f}" height="104" rx="8" fill="#0b1220" stroke="#1e293b"/>')
    vis_max = max([v for _, v in vis_c if v is not None] + [20.0]) * 1.15
    if len(vis_c) >= 2:
        pts_v = [(ax(t), 182.0 - (v / vis_max) * 84.0) for t, v in vis_c if v is not None]
        if len(pts_v) >= 2:
            area_d = f"M {pts_v[0][0]:.1f} 186 L " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts_v) + f" L {pts_v[-1][0]:.1f} 186 Z"
            arc_parts.append(f'<path d="{area_d}" fill="rgba(56,189,248,0.18)"/>')
            arc_parts.append(f'<polyline points="{_svg_polyline(pts_v)}" fill="none" stroke="{TOOL_CYAN}" stroke-width="2"/>')
    sp_max = max([v for _, v in sp_c if v is not None] + [180.0]) * 1.15
    if any(v > 0.0 for _, v in sp_c if v is not None):
        pts_s = [(ax(t), 182.0 - (v / sp_max) * 84.0) for t, v in sp_c if v is not None]
        if len(pts_s) >= 2:
            arc_parts.append(f'<polyline points="{_svg_polyline(pts_s)}" fill="none" stroke="{TOOL_EMERALD}" stroke-width="1.8" opacity="0.9"/>')

    # Clickable Highlight ▲ pins (Tool Measured)
    for i, pk in enumerate(pks[:16]):
        px_k = ax(pk["t"])
        arc_parts.append(
            f'<g class="pin-node" data-peak-idx="{i}" tabindex="0">'
            f'<line x1="{px_k:.1f}" y1="98" x2="{px_k:.1f}" y2="184" stroke="rgba(34,211,238,0.35)" stroke-dasharray="3 3"/>'
            f'<polygon points="{px_k:.1f},88 {px_k + 7:.1f},100 {px_k - 7:.1f},100" fill="{TOOL_BRIGHT_CYAN}" stroke="#ecfeff" stroke-width="1"/>'
            f"</g>"
        )
    # Clickable Rehook ◆ pins (Agent Judgment)
    for i, rh in enumerate(rhs[:16]):
        rx_k = ax(rh["t"])
        arc_parts.append(
            f'<g class="pin-node" data-rehook-idx="{i}" tabindex="0">'
            f'<line x1="{rx_k:.1f}" y1="90" x2="{rx_k:.1f}" y2="174" stroke="rgba(244,63,94,0.35)" stroke-dasharray="3 3"/>'
            f'<polygon points="{rx_k:.1f},168 {rx_k + 7:.1f},175 {rx_k:.1f},182 {rx_k - 7:.1f},175" fill="{AGENT_ROSE}" stroke="#fff1f2" stroke-width="1"/>'
            f"</g>"
        )
    arc_parts.append("</svg>")
    arc_svg_html = "\n".join(arc_parts)

    # 2) Pre-rendered Inline SVG: Multi-Track Sparkline Explorer
    sp_w, sp_h = 1200.0, 260.0
    sp_l, sp_r = 128.0, 18.0
    sp_pw = sp_w - sp_l - sp_r

    def spx(t: float) -> float:
        return sp_l + (max(0.0, min(duration, t)) / duration) * sp_pw

    spark_specs: list[tuple[str, str, list[tuple[float, float | None]], str, bool]] = [
        ("画面变化/分", TOOL_CYAN, vis_c, "rgba(56,189,248,0.16)", False),
        ("镜内动效", TOOL_BRIGHT_CYAN, mot_c, "rgba(34,211,238,0.16)", False),
        ("口播语速", TOOL_EMERALD, sp_c, "rgba(16,185,129,0.16)", False),
        ("语调 F0", TOOL_MINT, f0_c, "none", True),
        ("音频能量", TOOL_SKY, en_c, "rgba(96,165,250,0.16)", False),
    ]
    sp_parts: list[str] = [
        f'<svg id="spark-svg" viewBox="0 0 {sp_w:.0f} {sp_h:.0f}" class="svg-responsive" role="img" aria-label="多轨交互节奏曲线">'
    ]
    lane_h = 42.0
    lane_gap = 8.0
    for idx_l, (lbl, stroke_c, curve_pts, fill_c, is_f0) in enumerate(spark_specs):
        y0 = 10.0 + idx_l * (lane_h + lane_gap)
        y1 = y0 + lane_h
        sp_parts.append(
            f'<text x="10" y="{y0 + 25:.1f}" fill="{TEXT_SECONDARY}" font-size="12">{html.escape(lbl)}</text>'
            f'<rect x="{sp_l:.1f}" y="{y0:.1f}" width="{sp_pw:.1f}" height="{lane_h:.1f}" rx="6" fill="#0b1220" stroke="#1e293b"/>'
        )
        vals = [v for _, v in curve_pts if v is not None and (not is_f0 or v > 0.0)]
        if vals:
            vmin = min(vals) if is_f0 or lbl == "音频能量" else 0.0
            vmax = max(vals)
            if vmax - vmin < 1e-3:
                vmax = vmin + 1.0
            if is_f0:
                run: list[tuple[float, float]] = []
                for t, v in curve_pts:
                    if v is not None and v > 0.0:
                        py = y1 - 5.0 - ((v - vmin) / (vmax - vmin)) * (lane_h - 10.0)
                        run.append((spx(t), py))
                    else:
                        if len(run) >= 2:
                            sp_parts.append(f'<polyline points="{_svg_polyline(run)}" fill="none" stroke="{stroke_c}" stroke-width="1.8"/>')
                        run = []
                if len(run) >= 2:
                    sp_parts.append(f'<polyline points="{_svg_polyline(run)}" fill="none" stroke="{stroke_c}" stroke-width="1.8"/>')
            else:
                pts = [(spx(t), y1 - 5.0 - ((v - vmin) / (vmax - vmin)) * (lane_h - 10.0)) for t, v in curve_pts if v is not None]
                if len(pts) >= 2:
                    if fill_c != "none":
                        ad = f"M {pts[0][0]:.1f} {y1 - 2:.1f} L " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + f" L {pts[-1][0]:.1f} {y1 - 2:.1f} Z"
                        sp_parts.append(f'<path d="{ad}" fill="{fill_c}"/>')
                    sp_parts.append(f'<polyline points="{_svg_polyline(pts)}" fill="none" stroke="{stroke_c}" stroke-width="1.8"/>')
        else:
            empty_msg = "无人声 / 无基频" if is_f0 else "无信号"
            sp_parts.append(f'<text x="{sp_l + 12:.1f}" y="{y0 + 25:.1f}" fill="{TEXT_MUTED}" font-size="11">{empty_msg}</text>')
    sp_parts.append(
        f'<line id="spark-crosshair" x1="{sp_l:.1f}" y1="8" x2="{sp_l:.1f}" y2="{sp_h - 8:.1f}" stroke="{TOOL_BRIGHT_CYAN}" stroke-width="1.5" stroke-dasharray="4 3" opacity="0"/>'
        f'<rect id="spark-hit" x="{sp_l:.1f}" y="8" width="{sp_pw:.1f}" height="{sp_h - 16:.1f}" fill="transparent" style="cursor:crosshair"/>'
        "</svg>"
    )
    spark_svg_html = "\n".join(sp_parts)

    # 3) Pre-rendered Inline SVG: Template Donut
    top6_tpl = templates[:6]
    donut_parts: list[str] = ['<svg id="donut-svg" viewBox="0 0 220 220" width="210" height="210" role="img" aria-label="视觉模板占比">']
    total_tpl_dur = sum(t["total_duration_s"] for t in templates)
    cov_pct = min(100, round((total_tpl_dur / max(1.0, duration)) * 100.0)) if total_tpl_dur > 0 else 0
    if top6_tpl and sum(t["total_duration_s"] for t in top6_tpl) > 0.0:
        other_d = max(0.0, duration - sum(t["total_duration_s"] for t in top6_tpl))
        sl_list: list[tuple[int | None, float, str]] = [
            (i, t["total_duration_s"], _TPL_COLORS[i % (len(_TPL_COLORS) - 1)]) for i, t in enumerate(top6_tpl)
        ]
        if other_d > 0.1:
            sl_list.append((None, other_d, "#334155"))
        tot = max(1e-6, sum(v for _, v, _ in sl_list))
        ang = -90.0
        for idx_s, val, col in sl_list:
            swp = (val / tot) * 360.0
            if swp >= 0.8:
                d_path = _svg_donut_arc(110.0, 110.0, 96.0, 56.0, ang, ang + swp)
                attr = f'class="tpl-slice" data-tpl-idx="{idx_s}"' if idx_s is not None else 'class="tpl-slice-other"'
                donut_parts.append(f'<path {attr} d="{d_path}" fill="{col}" stroke="{CARD_BG}" stroke-width="2"/>')
            ang += swp
    else:
        donut_parts.append('<circle cx="110" cy="110" r="76" fill="none" stroke="#1e293b" stroke-width="38"/>')
    donut_parts.append(
        f'<text x="110" y="106" text-anchor="middle" fill="{TEXT_PRIMARY}" font-size="20" font-weight="700">{len(templates)} 模板</text>'
        f'<text x="110" y="128" text-anchor="middle" fill="{TEXT_MUTED}" font-size="12">覆盖 {cov_pct}%</text>'
        "</svg>"
    )
    donut_svg_html = "\n".join(donut_parts)

    tpl_chips_html = "".join(
        f'<button type="button" class="tpl-chip" data-tpl-idx="{i}">'
        f'<span class="dot" style="background:{_TPL_COLORS[i % (len(_TPL_COLORS) - 1)]}"></span>'
        f'<span>{html.escape(t["display_alias"] if t["display_alias"].startswith(t["short_id"]) else (t["short_id"] + " " + t["display_alias"]))}</span>'
        f'<span class="chip-meta">{t["occurrence_count"]}次 · {t["share_pct"]}%</span>'
        f"</button>"
        for i, t in enumerate(top6_tpl)
    ) or '<span class="muted">未检出重复模板簇</span>'

    # 4) Pre-rendered Inline SVG: AV Association Excess Diverging Bar Chart
    shown_av = av_rows[:6]
    av_h = max(120, 34 + len(shown_av) * 34)
    av_parts: list[str] = [f'<svg viewBox="0 0 560 {av_h}" class="svg-responsive" role="img" aria-label="视听对齐实证图">']
    if shown_av:
        max_abs = max([15.0] + [abs(a["excess_pct"]) for a in shown_av]) * 1.15
        z_x = 310.0
        half_w = 118.0
        av_parts.append(f'<line x1="{z_x:.1f}" y1="18" x2="{z_x:.1f}" y2="{av_h - 8}" stroke="#475569" stroke-width="1"/>')
        av_parts.append(f'<text x="{z_x:.1f}" y="12" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10">0% 随机基线</text>')
        for i, row in enumerate(shown_av):
            ry = 26 + i * 34
            ex = row["excess_pct"]
            bw = max(3.0, (abs(ex) / max_abs) * half_w)
            bcol = TOOL_EMERALD if row["statistically_elevated"] else TOOL_NEUTRAL
            bx = z_x + 1.0 if ex >= 0.0 else z_x - bw - 1.0
            sign = "+" if ex > 0 else ""
            val_col = "#6ee7b7" if row["statistically_elevated"] else TEXT_MUTED
            av_parts.append(
                f'<text x="4" y="{ry + 15}" fill="{TEXT_SECONDARY}" font-size="12">{html.escape(row["label_zh"])}</text>'
                f'<rect x="{bx:.1f}" y="{ry + 3}" width="{bw:.1f}" height="16" rx="4" fill="{bcol}"/>'
                f'<text x="444" y="{ry + 15}" fill="{val_col}" font-size="11">{sign}{ex:.1f}% (z={row["z_score"]:.1f})</text>'
            )
    else:
        av_parts.append(f'<text x="12" y="64" fill="{TEXT_MUTED}" font-size="13">无视听对齐实测数据</text>')
    av_parts.append("</svg>")
    av_svg_html = "\n".join(av_parts)

    total_tr = sum(c for _, c in transitions)
    tr_bar_html = "".join(
        f'<span class="tr-pill"><i style="background:{_TRANSITION_COLORS.get(tn.lower(), _TPL_COLORS[i % len(_TPL_COLORS)])}"></i>'
        f"{html.escape(tn)} {cnt} ({round(cnt / max(1, total_tr) * 100)}%)</span>"
        for i, (tn, cnt) in enumerate(transitions[:6])
    ) or '<span class="muted">无转场记录</span>'

    # 5) Bottom 4 Visual Summary Cards + 3 Actionable Rules
    four_cards_html = "".join(
        f'<div class="mini-card {"card-agent" if four_cards[k]["source_kind"] == "agent" else "card-tool"}">'
        f'<div class="mini-top"><span class="mini-title">{html.escape(four_cards[k]["title"])} · {html.escape(four_cards[k]["timing"])}</span>'
        f'<span class="badge {"badge-agent" if four_cards[k]["source_kind"] == "agent" else "badge-tool"}">{html.escape(four_cards[k]["badge"])}</span></div>'
        f'<div class="mini-head">{html.escape(four_cards[k]["headline"])}</div>'
        f'<div class="mini-desc">{html.escape(four_cards[k]["detail"])}</div>'
        f"</div>"
        for k in ("hook", "peak", "twist", "ending")
    )

    rules_html = "".join(
        f'<div class="rule-chip"><span class="rule-num">0{i + 1}</span><span>{html.escape(_short(r, 96))}</span></div>'
        for i, r in enumerate(top3_rules[:3])
    )

    # Compact interactive payload (STRICTLY NO verbatim transcript / NO raw shot table)
    payload = {
        "duration": round(duration, 2),
        "segments": [
            {
                "index": s["index"],
                "title": s["title"],
                "time_range": s["time_range"],
                "start_s": s["start_s"],
                "end_s": s["end_s"],
                "share_label": s["share_label"],
                "role": s["role"],
                "persuasion": s["persuasion"],
                "transition": s["transition_to_next"],
                "cuts_per_min": s["cuts_per_min"],
                "chars_per_min": s["chars_per_min"],
                "music_ratio_pct": s["music_ratio_pct"],
            }
            for s in segs
        ],
        "peaks": pks[:16],
        "rehooks": rhs[:16],
        "templates": top6_tpl,
        "curves": {
            "visual": _downsample_curve(vis_c, 180),
            "motion": _downsample_curve(mot_c, 180),
            "speech": _downsample_curve(sp_c, 180),
            "f0": _downsample_curve(f0_c, 180),
            "energy": _downsample_curve(en_c, 180),
        },
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    res_label = f"{src_w}×{src_h}" if src_w > 0 and src_h > 0 else "未知分辨率"
    bpm_label = f"{round(bpm_v)} BPM" if bpm_v and bpm_v > 0 else "无稳BPM"
    review_badge = (
        '<span class="kpi-pill kpi-ok">Agent 已复核</span>'
        if review_applied
        else '<span class="kpi-pill kpi-warn">仅工具测量 · 待复核</span>'
    )
    skeleton_html = (
        f'<div class="skeleton-bar"><span class="badge badge-agent">结构骨架</span> {html.escape(skeleton)}</div>'
        if skeleton
        else ""
    )
    rules_badge_cls = "badge-agent" if rules_tag == "Agent判断" else "badge-tool"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · 视频拆解图谱 Atlas</title>
<style>
:root {{
  --bg: #070b14;
  --glass: rgba(15, 23, 42, 0.78);
  --border: rgba(148, 163, 184, 0.16);
  --text: #f8fafc;
  --sub: #cbd5e1;
  --muted: #94a3b8;
  --tool-cyan: #38bdf8;
  --tool-emerald: #10b981;
  --tool-indigo: #818cf8;
  --tool-teal: #2dd4bf;
  --agent-amber: #f59e0b;
  --agent-rose: #f43f5e;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  background: radial-gradient(circle at 12% 0%, #10203a 0%, var(--bg) 48%);
  color: var(--text);
  font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, -apple-system, sans-serif;
  line-height: 1.5;
  padding: 20px 24px 48px;
}}
.wrap {{ max-width: 1360px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
.header {{
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  padding: 18px 22px; background: var(--glass); border: 1px solid var(--border); border-radius: 16px;
}}
.header h1 {{ font-size: 22px; font-weight: 700; letter-spacing: 0.2px; }}
.header-sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
.kpi-strip {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
.kpi-pill {{
  font-size: 12px; padding: 4px 10px; border-radius: 999px;
  background: rgba(56,189,248,0.12); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.35);
}}
.kpi-ok {{ background: rgba(16,185,129,0.15); color: #6ee7b7; border-color: rgba(16,185,129,0.45); }}
.kpi-warn {{ background: rgba(245,158,11,0.14); color: #fde68a; border-color: rgba(245,158,11,0.45); }}
.legend-bar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12px; }}
.badge {{
  display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 600;
}}
.badge-tool {{ background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }}
.badge-agent {{ background: rgba(244,63,94,0.14); color: #fda4af; border: 1px solid rgba(244,63,94,0.45); }}
.badge-hybrid {{ background: rgba(129,140,248,0.16); color: #c7d2fe; border: 1px solid rgba(129,140,248,0.45); }}
.card {{
  background: var(--glass); border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px;
}}
.card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; }}
.card-head h2 {{ font-size: 16px; font-weight: 600; }}
.skeleton-bar {{
  font-size: 13px; color: #fde68a; background: rgba(245,158,11,0.08);
  border: 1px solid rgba(245,158,11,0.28); border-radius: 10px; padding: 8px 12px; margin-bottom: 12px;
}}
.svg-responsive {{ width: 100%; height: auto; display: block; }}
.seg-node, .pin-node, .tpl-slice {{ cursor: pointer; transition: opacity 0.15s ease; }}
.seg-node:hover, .pin-node:hover, .tpl-slice:hover {{ opacity: 0.85; }}
.inspector {{
  margin-top: 10px; padding: 12px 14px; border-radius: 10px;
  background: rgba(9, 14, 26, 0.72); border: 1px solid rgba(148,163,184,0.18);
  font-size: 13px; color: var(--sub); display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center;
}}
.readout-bar {{
  display: flex; flex-wrap: wrap; gap: 8px 16px; font-size: 12px; color: var(--sub);
  padding: 8px 12px; background: rgba(9, 14, 26, 0.72); border-radius: 10px;
  border: 1px solid rgba(56,189,248,0.22); margin-bottom: 10px;
}}
.readout-bar strong {{ color: var(--tool-cyan); }}
.grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
.donut-row {{ display: flex; flex-wrap: wrap; gap: 18px; align-items: center; }}
.chip-list {{ display: flex; flex-direction: column; gap: 8px; flex: 1; min-width: 240px; }}
.tpl-chip {{
  display: flex; align-items: center; gap: 8px; padding: 7px 10px; border-radius: 10px;
  background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(148,163,184,0.2);
  color: var(--text); font-size: 12px; cursor: pointer; text-align: left;
}}
.tpl-chip:hover, .tpl-chip.active {{ border-color: var(--tool-cyan); background: rgba(56,189,248,0.12); }}
.tpl-chip .dot {{ width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }}
.chip-meta {{ margin-left: auto; color: var(--muted); font-size: 11px; }}
.bom-strip {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-top: 14px; }}
.bom-box {{
  background: rgba(9, 14, 26, 0.72); border: 1px solid rgba(148,163,184,0.15);
  border-radius: 10px; padding: 8px; text-align: center;
}}
.bom-val {{ font-size: 18px; font-weight: 700; color: var(--tool-cyan); }}
.bom-lbl {{ font-size: 11px; color: var(--muted); }}
.tr-strip {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border); }}
.tr-pill {{
  display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--sub);
  background: rgba(9,14,26,0.7); padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border);
}}
.tr-pill i {{ width: 8px; height: 8px; border-radius: 2px; display: inline-block; }}
.grid-4 {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
.mini-card {{
  padding: 12px 14px; border-radius: 12px; background: rgba(9, 14, 26, 0.72);
  border: 1px solid var(--border); border-left-width: 3px;
}}
.card-tool {{ border-left-color: var(--tool-cyan); }}
.card-agent {{ border-left-color: var(--agent-rose); }}
.mini-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 6px; }}
.mini-title {{ font-size: 12px; color: var(--muted); }}
.mini-head {{ font-size: 14px; font-weight: 600; color: var(--text); margin-bottom: 4px; }}
.mini-desc {{ font-size: 12px; color: var(--sub); }}
.rules-row {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 12px; }}
.rule-chip {{
  display: flex; align-items: center; gap: 10px; padding: 10px 14px; border-radius: 12px;
  background: rgba(9, 14, 26, 0.72); border: 1px solid rgba(245,158,11,0.28); font-size: 13px;
}}
.rule-num {{
  font-size: 12px; font-weight: 700; color: var(--agent-amber);
  background: rgba(245,158,11,0.14); padding: 2px 7px; border-radius: 6px;
}}
details.gallery {{ background: var(--glass); border: 1px solid var(--border); border-radius: 16px; padding: 14px 20px; }}
details.gallery summary {{ cursor: pointer; font-size: 14px; font-weight: 600; color: var(--sub); }}
.gallery-imgs {{ display: flex; flex-direction: column; gap: 16px; margin-top: 14px; }}
.gallery-imgs img {{ width: 100%; border-radius: 10px; border: 1px solid var(--border); }}
.muted {{ color: var(--muted); font-size: 12px; }}
@media (max-width: 960px) {{
  .grid-2, .grid-4, .rules-row {{ grid-template-columns: 1fr; }}
  .bom-strip {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
}}
</style>
</head>
<body>
<div class="wrap">
  <header class="header">
    <div>
      <h1>{html.escape(title)} · 拆解图谱 Atlas</h1>
      <div class="header-sub">图谱优先 · 严格区分客观信号与复核判断 · 无冗余正文与工程日志</div>
    </div>
    <div class="kpi-strip">
      <span class="kpi-pill">{html.escape(res_label)}</span>
      <span class="kpi-pill">全长 {format_mmss(duration)}</span>
      <span class="kpi-pill">{len(shots)} 镜 ({cpm} 刀/分)</span>
      <span class="kpi-pill">{html.escape(bpm_label)}</span>
      <span class="kpi-pill">BGM {round(bgm_pct)}%</span>
      {review_badge}
    </div>
    <div class="legend-bar">
      <span class="badge badge-tool">〔工具测量〕青 / 绿 / 靛 / 青绿</span>
      <span class="badge badge-agent">〔Agent 判断〕琥珀 / 玫瑰</span>
      <span class="badge badge-hybrid">〔混合图谱〕同轴联动</span>
    </div>
  </header>

  <section class="card">
    <div class="card-head">
      <h2>① 交互式结构与张力流图</h2>
      <div>
        <span class="badge badge-agent">结构段 / 反转◆</span>
        <span class="badge badge-tool">画面+语速张力 / 高光▲</span>
      </div>
    </div>
    {skeleton_html}
    {arc_svg_html}
    <div id="arc-inspector" class="inspector">点击上方任意结构段落块、▲ 高光峰值或 ◆ 反转再钩点，查看精简视听卡片。</div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>② 多轨交互节奏曲线</h2>
      <span class="badge badge-tool">〔工具测量〕鼠标悬停查看任意时刻多维指标</span>
    </div>
    <div id="spark-readout" class="readout-bar">
      <span>时间 <strong id="rd-t">0:00</strong></span>
      <span>段落 <strong id="rd-seg">—</strong></span>
      <span>画面变化 <strong id="rd-vis">—</strong></span>
      <span>镜内动效 <strong id="rd-mot">—</strong></span>
      <span>口播语速 <strong id="rd-sp">—</strong></span>
      <span>语调 F0 <strong id="rd-f0">—</strong></span>
      <span>音频能量 <strong id="rd-en">—</strong></span>
    </div>
    {spark_svg_html}
  </section>

  <section class="grid-2">
    <div class="card">
      <div class="card-head">
        <h2>③ 视觉模板与资产构成</h2>
        <span class="badge badge-tool">〔工具测量〕点击模板查看复用详情</span>
      </div>
      <div class="donut-row">
        {donut_svg_html}
        <div class="chip-list">{tpl_chips_html}</div>
      </div>
      <div id="tpl-inspector" class="inspector">点击左侧圆环或模板标签，查看占比、配色、来源状态与重建路径。</div>
      <div class="bom-strip">
        <div class="bom-box"><div class="bom-val">{bom["templates"]}</div><div class="bom-lbl">视觉模板</div></div>
        <div class="bom-box"><div class="bom-val">{bom["embedded"]}</div><div class="bom-lbl">嵌入资产</div></div>
        <div class="bom-box"><div class="bom-val">{bom["stickers"]}</div><div class="bom-lbl">贴纸/HUD</div></div>
        <div class="bom-box"><div class="bom-val">{bom["sfx_motifs"]}</div><div class="bom-lbl">音效母题</div></div>
        <div class="bom-box"><div class="bom-val">{bom["tracked_text"]}</div><div class="bom-lbl">追踪字效</div></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>④ 视听对齐实证 (vs 随机基线) & 转场</h2>
        <span class="badge badge-tool">〔工具测量〕循环移位显著性检验</span>
      </div>
      {av_svg_html}
      <div class="tr-strip">{tr_bar_html}</div>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>⑤ 开头 / 高光 / 反转 / 结尾 与 3 条可抄规律</h2>
      <span class="badge {rules_badge_cls}">{html.escape(rules_tag)}</span>
    </div>
    <div class="grid-4">{four_cards_html}</div>
    <div class="rules-row">{rules_html}</div>
  </section>

  <details class="gallery">
    <summary>展开高清静态图谱（overview_atlas.png · 10轨 rhythm_atlas.png）</summary>
    <div class="gallery-imgs">
      <img src="overview_atlas.png" alt="一页拆解总览图谱">
      <img src="rhythm_atlas.png" alt="10轨共享时间轴节奏图谱">
    </div>
  </details>
</div>

<script id="atlas-data" type="application/json">{safe_json}</script>
<script>
(function() {{
  const data = JSON.parse(document.getElementById("atlas-data").textContent || "{{}}");
  const fmt = (sec) => {{
    const s = Math.max(0, Math.round(sec || 0));
    const m = Math.floor(s / 60);
    return m + ":" + String(s % 60).padStart(2, "0");
  }};
  const esc = (s) => String(s || "").replace(/[&<>"]/g, (c) => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));

  const arcBox = document.getElementById("arc-inspector");
  document.querySelectorAll("[data-seg-idx]").forEach((el) => {{
    el.addEventListener("click", () => {{
      const s = (data.segments || [])[Number(el.dataset.segIdx)];
      if (!s) return;
      const metrics = [
        s.cuts_per_min != null ? ("切镜 " + s.cuts_per_min + "/分") : "",
        s.chars_per_min != null ? ("语速 " + Math.round(s.chars_per_min) + "字/分") : "",
        s.music_ratio_pct != null ? ("配乐 " + Math.round(s.music_ratio_pct) + "%") : ""
      ].filter(Boolean).join(" · ");
      arcBox.innerHTML =
        '<span class="badge badge-agent">结构段落</span>' +
        '<strong>' + esc(s.title) + ' (' + esc(s.time_range) + ' · ' + esc(s.share_label) + ')</strong>' +
        (s.role ? '<span>作用: ' + esc(s.role) + '</span>' : '') +
        (s.transition ? '<span>衔接: ' + esc(s.transition) + '</span>' : '') +
        (metrics ? '<span class="badge badge-tool">' + esc(metrics) + '</span>' : '');
    }});
  }});

  document.querySelectorAll("[data-peak-idx]").forEach((el) => {{
    el.addEventListener("click", () => {{
      const p = (data.peaks || [])[Number(el.dataset.peakIdx)];
      if (!p) return;
      arcBox.innerHTML =
        '<span class="badge badge-tool">工具高光 ▲</span>' +
        '<strong>' + esc(p.time_label) + ' · ' + esc(p.label) + ' (分值 ' + p.score + ')</strong>' +
        '<span>共振信号: ' + esc((p.signals || []).join(" / ") || "多轨峰值") + '</span>';
    }});
  }});

  document.querySelectorAll("[data-rehook-idx]").forEach((el) => {{
    el.addEventListener("click", () => {{
      const r = (data.rehooks || [])[Number(el.dataset.rehookIdx)];
      if (!r) return;
      arcBox.innerHTML =
        '<span class="badge badge-agent">反转/再钩 ◆</span>' +
        '<strong>' + esc(r.time_label) + ' [' + esc(r.type) + ']</strong>' +
        '<span>' + esc(r.note || "注意力回收节点") + '</span>';
    }});
  }});

  const tplBox = document.getElementById("tpl-inspector");
  const selectTpl = (idx) => {{
    const t = (data.templates || [])[idx];
    if (!t) return;
    document.querySelectorAll(".tpl-chip").forEach((b) => b.classList.toggle("active", Number(b.dataset.tplIdx) === idx));
    const sw = (t.palette || []).map((hx) => '<span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:' + esc(hx) + ';border:1px solid #475569;vertical-align:middle;margin-right:4px"></span>').join("");
    tplBox.innerHTML =
      '<span class="badge badge-tool">' + esc(t.short_id) + '</span>' +
      '<strong>' + esc(t.display_alias) + '</strong>' +
      '<span>出现 ' + t.occurrence_count + ' 次 · 累计 ' + t.total_duration_s + 's (' + t.share_pct + '%)</span>' +
      '<span>来源: ' + esc(t.source_status) + ' / 版权: ' + esc(t.rights_status) + '</span>' +
      (sw ? '<span>主色: ' + sw + '</span>' : '') +
      '<span>复用: ' + esc(t.recreation_ref) + '</span>';
  }};
  document.querySelectorAll("[data-tpl-idx]").forEach((el) => {{
    el.addEventListener("click", () => selectTpl(Number(el.dataset.tplIdx)));
  }});

  const nearest = (arr, t) => {{
    if (!arr || !arr.length) return null;
    let lo = 0, hi = arr.length - 1;
    while (lo < hi) {{
      const mid = (lo + hi) >> 1;
      if (arr[mid][0] < t) lo = mid + 1; else hi = mid;
    }}
    return arr[lo][1];
  }};

  const hit = document.getElementById("spark-hit");
  const line = document.getElementById("spark-crosshair");
  const svg = document.getElementById("spark-svg");
  if (hit && line && svg) {{
    hit.addEventListener("mousemove", (ev) => {{
      const rect = svg.getBoundingClientRect();
      const vx = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 1200;
      const clamped = Math.max(128, Math.min(1182, vx));
      const t = ((clamped - 128) / (1182 - 128)) * (data.duration || 1);
      line.setAttribute("x1", clamped.toFixed(1));
      line.setAttribute("x2", clamped.toFixed(1));
      line.setAttribute("opacity", "1");
      document.getElementById("rd-t").textContent = fmt(t);
      const seg = (data.segments || []).find((s) => t >= s.start_s && t <= s.end_s);
      document.getElementById("rd-seg").textContent = seg ? seg.title : "—";
      const v = nearest(data.curves.visual, t);
      const m = nearest(data.curves.motion, t);
      const sp = nearest(data.curves.speech, t);
      const f0 = nearest(data.curves.f0, t);
      const en = nearest(data.curves.energy, t);
      document.getElementById("rd-vis").textContent = v != null ? (Math.round(v) + " 次/分") : "—";
      document.getElementById("rd-mot").textContent = m != null ? String(Math.round(m)) : "—";
      document.getElementById("rd-sp").textContent = sp != null ? (Math.round(sp) + " 字/分") : "—";
      document.getElementById("rd-f0").textContent = (f0 != null && f0 > 0) ? (Math.round(f0) + " Hz") : "无人声/无基频";
      document.getElementById("rd-en").textContent = en != null ? (en.toFixed(1) + " dB") : "—";
    }});
    hit.addEventListener("mouseleave", () => line.setAttribute("opacity", "0"));
  }}
}})();
</script>
</body>
</html>
"""


def render_human_atlas(
    out_dir: Path,
    *,
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
    font_path: Path | None = None,
) -> dict[str, Path]:
    """Generate ONLY the 3 allowlisted visual outputs under `out_dir / "human"`."""
    human_dir = out_dir / "human"
    human_dir.mkdir(parents=True, exist_ok=True)

    rhythm_tracks_v2 = performance_timeline.get("rhythm_tracks_v2") or {}
    aj = _extract_agent_judgment(structure_blueprint)
    title = str(run_envelope.get("title") or run_envelope.get("run_id") or "参考视频").strip()

    rhythm_path = human_dir / "rhythm_atlas.png"
    overview_path = human_dir / "overview_atlas.png"
    atlas_html_path = human_dir / "atlas.html"

    render_rhythm_atlas_png(
        rhythm_tracks_v2=rhythm_tracks_v2,
        segments=list(aj.get("segments") or []),
        highlights=list(structure_blueprint.get("highlight_peaks") or []),
        rehooks=list(aj.get("rehooks") or []),
        out_path=rhythm_path,
        title=title,
        font_path=font_path,
    )
    render_overview_atlas_png(
        run_envelope=run_envelope,
        assets_manifest=assets_manifest,
        performance_timeline=performance_timeline,
        structure_blueprint=structure_blueprint,
        out_path=overview_path,
        font_path=font_path,
    )
    html_text = _build_atlas_html(
        run_envelope=run_envelope,
        assets_manifest=assets_manifest,
        performance_timeline=performance_timeline,
        structure_blueprint=structure_blueprint,
    )
    atlas_html_path.write_text(html_text, encoding="utf-8")

    outputs: dict[str, Path] = {
        "atlas.html": atlas_html_path,
        "overview_atlas.png": overview_path,
        "rhythm_atlas.png": rhythm_path,
    }
    if set(outputs.keys()) != set(HUMAN_VIDEO_ALLOWLIST):
        raise RuntimeError(f"Human atlas output keys drifted from HUMAN_VIDEO_ALLOWLIST: {set(outputs.keys())}")
    return outputs
