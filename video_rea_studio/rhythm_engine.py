"""Measured rhythm, boundary candidates, 4-layer production telemetry, ducking, and word-sync."""

from __future__ import annotations

import json
import re
import statistics
import wave
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from video_rea_studio.analyzer import PRODUCTION_LABEL_ZH, count_spoken_units, is_douyin_ui_sidebar_cue

_PUNCT_SPACE_RE = re.compile(r"[\s，。、,.!！?？:：;；·•'\"“”‘’（）()\[\]【】\-—_~]+")
_ARABIC_NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
_HUD_TIMECODE_RE = re.compile(r"^(?:REC\s*)?\d{1,2}:\d{2}(?::\d{2}){1,2}(?:\s+.*)?$", re.IGNORECASE)
_CODE_WALL_RE = re.compile(
    r"(\{\{|\}\}|</div>|<div|style=|rgba\(|linear-gradient|const\s*[A-Za-z0-9_]+=|Math\.|=>|⇒|borderRadius|AbsoluteFill|position:|textAlign|padding:|overflow:)",
    re.IGNORECASE,
)
_BARE_TIMECODE_RE = re.compile(r"^[\d:/.\s-]+$")
_SELF_INTRO_RE = re.compile(
    r"(大家好.{0,4}我是|我是(?!(?:为了|用|在|从|把|拿|先|才|就|也|都|还|没|不|会|要|想|跟|给|对|靠|照|按|真|一|这|那))[\u4e00-\u9fffA-Za-z0-9]{1,8}|我叫[\u4e00-\u9fffA-Za-z0-9]{1,8}|这里是[\u4e00-\u9fffA-Za-z0-9]{1,8})"
)

_TRANSITION_PREFIXES: tuple[str, ...] = (
    "所以",
    "不过",
    "接下来",
    "除此之外",
    "那",
    "先",
    "最后",
    "等",
    "其实",
    "但是",
    "然后",
    "至于",
    "除了",
    "拿",
    "正式",
    "到了",
    "一旦",
    "现在",
    "顺着",
    "咱们",
    "再",
)

_FIRST_PERSON_JUDGMENT_PATTERNS: tuple[str, ...] = (
    "我觉得",
    "我更推荐",
    "我更倾向",
    "我亲测",
    "我建议",
    "我认为",
    "我个人",
    "我主要",
    "我发现",
    "我专门",
    "我还是",
    "我这边",
    "我走的是",
    "我自己",
    "我一般",
    "我会",
    "我只管",
    "我拿",
    "我就",
    "我是为了",
    "我一直",
    "我肯定",
    "我研究",
    "我其实",
    "我特意",
    "我不会",
    "我不",
)


def format_mmss(seconds: float) -> str:
    """Format seconds as `m:ss` (e.g., `0:00`, `4:28`, `8:41`)."""
    sec = max(0, round(float(seconds)))
    m, s = divmod(sec, 60)
    return f"{m}:{s:02d}"


def format_mmss_tenth(seconds: float) -> str:
    """Format seconds as `m:ss.t` for precise sync examples."""
    val = max(0.0, float(seconds))
    m = int(val // 60)
    rem = val - m * 60
    return f"{m}:{rem:04.1f}"


def _clean_chars(text: str) -> str:
    return _PUNCT_SPACE_RE.sub("", text or "")


def _short_cue(text: str, max_chars: int = 7) -> str:
    clean = _clean_chars(text)
    if not clean:
        return "-"
    return clean if len(clean) <= max_chars else clean[: max_chars - 1] + "…"


def load_segments_with_words(run_dir: Path) -> list[dict[str, Any]]:
    """Load Whisper segments including word-level timestamps from `speech/segments.jsonl`."""
    seg_path = run_dir / "speech" / "segments.jsonl"
    if not seg_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw in seg_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s:
            out.append(json.loads(s))
    return out


def extract_word_timeline(segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Flatten Whisper word-level timestamps and compute exact pauses >= 0.4s."""
    words: list[dict[str, Any]] = []
    for seg in segments:
        seg_words = seg.get("words") or []
        if seg_words:
            for w in seg_words:
                txt = str(w.get("word") or "").strip()
                if not txt:
                    continue
                s0 = float(w.get("start") or seg.get("start") or 0.0)
                s1 = max(s0, float(w.get("end") or s0))
                words.append({"start": round(s0, 3), "end": round(s1, 3), "word": txt})
        else:
            txt = str(seg.get("text") or "").strip()
            if txt:
                s0 = float(seg.get("start") or 0.0)
                s1 = max(s0, float(seg.get("end") or s0))
                words.append({"start": round(s0, 3), "end": round(s1, 3), "word": txt})

    words.sort(key=lambda item: (item["start"], item["end"]))
    pauses: list[dict[str, Any]] = []
    prev_end: float | None = None
    for w in words:
        if prev_end is not None:
            gap = w["start"] - prev_end
            if gap >= 0.4:
                pauses.append(
                    {
                        "t": round(prev_end, 3),
                        "end": round(w["start"], 3),
                        "dur": round(gap, 2),
                        "strong": gap >= 0.8,
                        "time_label": format_mmss(w["start"]),
                        "next_cue": _short_cue(w["word"], 6),
                    }
                )
        prev_end = max(prev_end, w["end"]) if prev_end is not None else w["end"]
    return words, pauses


def extract_visual_events(breakdown: dict[str, Any]) -> dict[str, Any]:
    """Extract timestamped shot cuts and every keyframe visual change event across the video."""
    shots = list(breakdown.get("shots") or [])
    cuts: list[float] = []
    keyframes: list[dict[str, Any]] = []
    for idx, s in enumerate(shots, start=1):
        s_idx = int(s.get("index") or idx)
        s_id = str(s.get("id") or f"shot_{s_idx:03d}")
        start_s = round(float(s.get("start") or 0.0), 3)
        if idx > 1 and start_s > 0.0:
            cuts.append(start_s)
        first_frame = (s.get("assets") or {}).get("first_frame")
        for kf in s.get("keyframes") or []:
            t = round(float(kf.get("t") or start_s), 3)
            keyframes.append(
                {
                    "t": t,
                    "frame": kf.get("frame"),
                    "role": str(kf.get("role") or "change"),
                    "shot_index": s_idx,
                    "shot_id": s_id,
                    "first_frame": f"rea/{first_frame}" if first_frame else None,
                }
            )
    keyframes.sort(key=lambda item: float(item["t"]))
    return {"cuts": cuts, "keyframes": keyframes}


def _bbox_center(bbox: Any) -> tuple[float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    try:
        x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        return x + 0.5 * w, y + 0.5 * h
    except (TypeError, ValueError):
        return None


def _texts_similar(a: str, b: str) -> bool:
    na = _clean_chars(a).lower()
    nb = _clean_chars(b).lower()
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) >= 3 and (na in nb or nb in na):
        return True
    return SequenceMatcher(None, na, nb).ratio() >= 0.72


def deduplicate_text_events(
    raw_events: list[dict[str, Any]],
    *,
    max_gap_s: float = 8.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merge repeated OCR fragments by (text similarity + position/shot + time continuity).

    Separately collapses ticking HUD timecodes and filters background code-wall texture lines
    so counts reflect real packaging/foreground text elements rather than frame-by-frame OCR debris.
    """
    if not raw_events:
        return [], {"raw_fragments": 0, "hud_collapsed": 0, "bg_code_filtered": 0, "merged_count": 0}

    hud_collapsed = 0
    bg_code_filtered = 0
    filtered: list[dict[str, Any]] = []
    for ev in raw_events:
        txt = str(ev.get("text") or "").strip()
        band = str(ev.get("band") or "middle")
        # Collapse ticking REC timecodes and bare timestamps
        if (_HUD_TIMECODE_RE.match(txt) and band == "top") or (_BARE_TIMECODE_RE.match(txt) and ":" in txt):
            hud_collapsed += 1
            continue
        # Filter dense background code-wall texture lines (e.g. scrolling TSX source wallpaper)
        if _CODE_WALL_RE.search(txt):
            bg_code_filtered += 1
            continue
        clean = _clean_chars(txt)
        if len(clean) <= 1 and not txt.isdigit():
            continue
        if len(clean) == 2 and clean.isascii() and clean.isalpha() and clean.islower():
            continue
        filtered.append(dict(ev))

    filtered.sort(key=lambda item: (float(item["t0"]), float(item["t1"])))
    merged: list[dict[str, Any]] = []

    for ev in filtered:
        t0 = float(ev["t0"])
        t1 = max(t0, float(ev["t1"]))
        c_new = _bbox_center(ev.get("bbox"))
        band_new = str(ev.get("band") or "middle")
        shot_new = ev.get("shot")
        txt_new = str(ev["text"])
        na_new = _clean_chars(txt_new).lower()

        matched_track: dict[str, Any] | None = None
        for tr in reversed(merged):
            gap = t0 - float(tr["t1"])
            same_shot = shot_new is not None and shot_new == tr.get("shot")
            if gap > max_gap_s and not same_shot:
                continue
            if not _texts_similar(str(tr["text"]), txt_new):
                continue
            na_old = _clean_chars(str(tr["text"])).lower()
            exact_same = na_old == na_new
            c_old = _bbox_center(tr.get("bbox"))
            same_pos = False
            if same_shot and exact_same:
                # Sliding UI cards/titles inside the same shot stay one visual text element
                same_pos = True
            elif c_new is not None and c_old is not None:
                dist = ((c_new[0] - c_old[0]) ** 2 + (c_new[1] - c_old[1]) ** 2) ** 0.5
                same_pos = dist <= 0.18 or (abs(c_new[1] - c_old[1]) <= 0.09 and band_new == tr.get("band"))
            else:
                same_pos = band_new == tr.get("band")
            if same_pos:
                matched_track = tr
                break

        if matched_track is not None:
            matched_track["t1"] = round(max(float(matched_track["t1"]), t1), 2)
            matched_track["duration_s"] = round(float(matched_track["t1"]) - float(matched_track["t0"]), 2)
            matched_track["merged_fragments"] = int(matched_track.get("merged_fragments", 1)) + 1
            if len(_clean_chars(txt_new)) > len(_clean_chars(str(matched_track["text"]))):
                matched_track["text"] = txt_new
        else:
            item = dict(ev)
            item["t0"] = round(t0, 2)
            item["t1"] = round(t1, 2)
            item["duration_s"] = round(max(0.1, t1 - t0), 2)
            item["merged_fragments"] = 1
            merged.append(item)

    merged.sort(key=lambda item: (float(item["t0"]), float(item["t1"])))
    stats = {
        "raw_fragments": len(raw_events),
        "hud_collapsed": hud_collapsed,
        "bg_code_filtered": bg_code_filtered,
        "merged_count": len(merged),
    }
    return merged, stats


def extract_text_events(
    run_dir: Path,
    breakdown: dict[str, Any],
    asset_pack: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Collect cleaned and deduplicated on-screen text timeline events."""
    ingest = asset_pack.get("ingest") or {}
    filter_ui = bool(
        ingest.get("cropped")
        or ingest.get("is_screen_recording_ui")
        or (int(ingest.get("work_height") or 0) > int(ingest.get("work_width") or 0))
    )

    events: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()

    def _add(item: dict[str, Any]) -> None:
        txt = str(item.get("text") or "").strip()
        if not txt:
            return
        bbox = item.get("bbox_median") or item.get("bbox")
        if filter_ui and is_douyin_ui_sidebar_cue(bbox, txt):
            return
        raw_t0 = item.get("t0") if item.get("t0") is not None else item.get("start")
        raw_t1 = item.get("t1") if item.get("t1") is not None else item.get("end")
        t0 = round(float(raw_t0 if isinstance(raw_t0, (int, float, str)) else 0.0), 2)
        t1 = round(float(raw_t1 if isinstance(raw_t1, (int, float, str)) else t0), 2)
        key = (txt.lower(), round(t0, 1))
        if key in seen:
            return
        seen.add(key)
        events.append(
            {
                "t0": t0,
                "t1": t1,
                "text": txt,
                "kind": str(item.get("kind") or "label"),
                "kind_zh": str(item.get("kind_zh") or "文字标注"),
                "band": str(item.get("band") or "middle"),
                "fill": item.get("fill") or (item.get("style") or {}).get("fill_name"),
                "style_zh": item.get("style_zh"),
                "anim_in": (item.get("anim_in") or {}).get("kind_zh")
                if isinstance(item.get("anim_in"), dict)
                else item.get("anim_in"),
                "anim_out": (item.get("anim_out") or {}).get("kind_zh")
                if isinstance(item.get("anim_out"), dict)
                else item.get("anim_out"),
                "bbox": bbox,
                "shot": item.get("shot"),
            }
        )

    # Prefer rea/packaging/timeline.json when populated (native OCR), plus cleaned asset_pack cues (sampled OCR).
    tl_path = run_dir / "rea" / "packaging" / "timeline.json"
    if tl_path.is_file():
        tl_data = json.loads(tl_path.read_text(encoding="utf-8"))
        for item in (tl_data.get("text") or []) if isinstance(tl_data, dict) else []:
            if isinstance(item, dict):
                _add(item)

    for item in (breakdown.get("packaging") or {}).get("text_cues") or []:
        if isinstance(item, dict):
            _add(item)

    for item in (asset_pack.get("packaging_pack") or {}).get("text_cues") or []:
        if isinstance(item, dict):
            _add(item)

    return deduplicate_text_events(events)


def detect_boundary_candidates(
    duration: float,
    segments: list[dict[str, Any]],
    pauses: list[dict[str, Any]],
    breakdown: dict[str, Any],
    scenes_data: dict[str, Any] | None = None,
    *,
    merge_window_s: float = 2.0,
) -> list[dict[str, Any]]:
    """Detect candidate structural boundaries where pause, music, scene, or verbal transition signals cluster."""
    raw_signals: list[tuple[float, str, str]] = []

    # 1. Pauses >= 0.6s
    for p in pauses:
        if float(p["dur"]) >= 0.6:
            raw_signals.append((float(p["end"]), "停顿≥0.6s", f"停顿 {p['dur']}s"))

    # 2. Music section changes & segment start/stop
    music = (breakdown.get("audio") or {}).get("music") or {}
    for t in music.get("section_changes") or []:
        raw_signals.append((float(t), "配乐段落变化", f"配乐变化@{format_mmss(float(t))}"))
    m_segs = list(music.get("segments") or [])
    for idx, seg in enumerate(m_segs):
        if isinstance(seg, (list, tuple)) and len(seg) >= 2:
            a, b = float(seg[0]), float(seg[1])
            if a > 2.0 and (idx == 0 or a - float(m_segs[idx - 1][1]) >= 2.0):
                raw_signals.append((a, "配乐进入", f"配乐入@{format_mmss(a)}"))
            if b < duration - 2.0 and (idx == len(m_segs) - 1 or float(m_segs[idx + 1][0]) - b >= 2.0):
                raw_signals.append((b, "配乐停止", f"配乐停@{format_mmss(b)}"))

    # 3. Major scene changes / long shots (>= 6s) or non-cut transitions
    for idx, sh in enumerate(breakdown.get("shots") or [], start=1):
        if idx == 1:
            continue
        t = float(sh.get("start") or 0.0)
        dur = float(sh.get("duration") or 0.0)
        tr_raw = sh.get("transition_in")
        tr = tr_raw.get("type") if isinstance(tr_raw, dict) else str(tr_raw or "cut")
        if dur >= 6.0 or tr not in ("cut", "start"):
            raw_signals.append((t, "换场景/长镜", f"镜#{idx}({tr},{dur:.1f}s)"))
    if scenes_data:
        for sc in (scenes_data.get("scenes") or [])[1:]:
            t = float(sc.get("start") or 0.0)
            if t > 1.0:
                raw_signals.append((t, "场景切换", f"{sc.get('id')}"))

    # 4. Verbal transition markers
    for seg in segments:
        txt = str(seg.get("text") or "").strip()
        t = float(seg.get("start") or 0.0)
        if t < 1.5 or not txt:
            continue
        for kw in _TRANSITION_PREFIXES:
            if txt.startswith(kw):
                raw_signals.append((t, "口头转场词", f"「{kw}…」"))
                break

    raw_signals.sort(key=lambda item: item[0])
    clusters: list[list[tuple[float, str, str]]] = []
    for sig in raw_signals:
        if not clusters or (sig[0] - clusters[-1][-1][0]) > merge_window_s:
            clusters.append([sig])
        else:
            clusters[-1].append(sig)

    candidates: list[dict[str, Any]] = []
    for cl in clusters:
        sig_types = list(dict.fromkeys(x[1] for x in cl))
        details = list(dict.fromkeys(x[2] for x in cl))
        has_strong_pause = any("停顿" in x[1] for x in cl)
        if len(sig_types) >= 2 or (has_strong_pause and any(float(p["dur"]) >= 1.0 and abs(float(p["end"]) - cl[0][0]) < 1.0 for p in pauses)):
            # Prefer verbal/pause anchor timestamp when present for clean narrative cuts.
            anchor_ts = [x[0] for x in cl if x[1] in ("口头转场词", "停顿≥0.6s")]
            t_mid = round(sum(anchor_ts) / len(anchor_ts) if anchor_ts else sum(x[0] for x in cl) / len(cl), 1)
            if t_mid < 2.0 or t_mid > duration - 2.0:
                continue
            candidates.append(
                {
                    "t": t_mid,
                    "time_label": format_mmss(t_mid),
                    "signal_count": len(sig_types),
                    "signals": sig_types,
                    "details": details[:5],
                }
            )
    return candidates


def compute_rhythm_tracks(
    duration: float,
    visual_events: dict[str, Any],
    words: list[dict[str, Any]],
    pauses: list[dict[str, Any]],
    breakdown: dict[str, Any],
    text_events: list[dict[str, Any]],
    *,
    window_s: float = 10.0,
) -> dict[str, Any]:
    """Compute synchronized 10s-window curves and discrete event rails on a shared [0, duration] axis."""
    dur = max(1.0, float(duration))
    step_s = 1.0 if dur <= 120.0 else 2.0
    times: list[float] = []
    cur = 0.0
    while cur < dur:
        times.append(round(cur, 2))
        cur += step_s
    if not times or times[-1] < dur - 0.1:
        times.append(round(dur, 2))

    kf_ts = [float(k["t"]) for k in visual_events["keyframes"]]
    word_mids = [(0.5 * (float(w["start"]) + float(w["end"])), len(_clean_chars(str(w["word"])))) for w in words]
    text_t0s = [float(e["t0"]) for e in text_events]

    half_w = window_s / 2.0
    visual_curve: list[tuple[float, float]] = []
    speech_curve: list[tuple[float, float]] = []
    text_curve: list[tuple[float, float]] = []

    for t in times:
        a = max(0.0, t - half_w)
        b = min(dur, t + half_w)
        span_min = max(1e-3, (b - a) / 60.0)
        v_cnt = sum(1 for kt in kf_ts if a <= kt <= b)
        c_cnt = sum(clen for wm, clen in word_mids if a <= wm <= b)
        tx_cnt = sum(1 for tt in text_t0s if a <= tt <= b)
        visual_curve.append((t, round(v_cnt / span_min, 1)))
        speech_curve.append((t, round(c_cnt / span_min, 1)))
        text_curve.append((t, round(tx_cnt / span_min, 1)))

    audio = breakdown.get("audio") or {}
    music = audio.get("music") or {}
    sfx_events = [round(float(e.get("t") or 0.0), 2) for e in (audio.get("sfx") or {}).get("events") or []]

    return {
        "duration": round(dur, 2),
        "window_s": window_s,
        "cuts": list(visual_events["cuts"]),
        "visual_change_curve": visual_curve,
        "speech_rate_curve": speech_curve,
        "pauses": list(pauses),
        "music_segments": list(music.get("segments") or []),
        "music_section_changes": [round(float(x), 2) for x in (music.get("section_changes") or [])],
        "sfx_events": sfx_events,
        "text_density_curve": text_curve,
    }


def compute_segment_metrics(
    segments_spec: list[dict[str, Any]],
    duration: float,
    visual_events: dict[str, Any],
    words: list[dict[str, Any]],
    pauses: list[dict[str, Any]],
    breakdown: dict[str, Any],
    text_events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compute tool-measured per-segment statistics strictly by timestamp boundaries."""
    dur_total = max(0.1, float(duration))
    cuts = list(visual_events["cuts"])
    kf_ts = [float(k["t"]) for k in visual_events["keyframes"]]
    music_segs = list(((breakdown.get("audio") or {}).get("music") or {}).get("segments") or [])

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    covered = 0.0
    prev_end: float | None = None

    for idx, seg in enumerate(segments_spec, start=1):
        a = max(0.0, float(seg.get("start_s") or 0.0))
        b = min(dur_total, float(seg.get("end_s") or a))
        if b < a:
            warnings.append(f"第 {idx} 段结束时间小于开始时间，已自动修正。")
            b = a
        if prev_end is not None and a < prev_end - 0.5:
            warnings.append(f"第 {idx} 段与上一段存在重叠（{a:.1f}s < {prev_end:.1f}s）。")
        span = max(0.1, b - a)
        span_min = span / 60.0
        covered += max(0.0, b - a)
        prev_end = max(prev_end, b) if prev_end is not None else b

        is_last = idx == len(segments_spec)
        cut_cnt = sum(1 for t in cuts if a < t <= (b + 1e-6 if is_last else b))
        kf_cnt = sum(1 for t in kf_ts if a <= t < (b + 0.05 if is_last else b))
        char_cnt = sum(
            len(_clean_chars(str(w["word"])))
            for w in words
            if a <= 0.5 * (float(w["start"]) + float(w["end"])) < (b + 0.05 if is_last else b)
        )
        mus_overlap = sum(
            max(0.0, min(b, float(m[1])) - max(a, float(m[0])))
            for m in music_segs
            if isinstance(m, (list, tuple)) and len(m) >= 2
        )
        # Nearest pause near segment opening [a - 1.2, a + 0.6]
        lead_pauses = [
            float(p["dur"])
            for p in pauses
            if a - 1.2 <= float(p["end"]) <= a + 0.6
        ]
        lead_pause = round(max(lead_pauses), 2) if (idx > 1 and lead_pauses) else 0.0
        new_text = sum(1 for e in text_events if a <= float(e["t0"]) < (b + 0.05 if is_last else b))
        share_pct = round((max(0.0, b - a) / dur_total) * 100.0, 1)

        rows.append(
            {
                "index": idx,
                "start_s": round(a, 2),
                "end_s": round(b, 2),
                "duration_s": round(max(0.0, b - a), 1),
                "time_range": f"{format_mmss(a)}–{format_mmss(b)}",
                "share_pct": share_pct,
                "share_label": f"{round(share_pct)}%" if share_pct >= 1.0 else f"{share_pct:.1f}%",
                "title": str(seg.get("title") or f"段落 {idx}").strip(),
                "role": str(seg.get("role") or "").strip(),
                "persuasion": str(seg.get("persuasion") or "").strip(),
                "evidence": str(seg.get("evidence") or "").strip(),
                "transition_to_next": str(seg.get("transition_to_next") or "").strip(),
                "cuts_per_min": round(cut_cnt / span_min, 1),
                "visual_changes_per_min": round(kf_cnt / span_min),
                "chars_per_min": round(char_cnt / span_min),
                "music_ratio_pct": round((mus_overlap / span) * 100.0),
                "leading_pause_s": lead_pause,
                "new_text_count": new_text,
            }
        )

    if rows and covered < dur_total * 0.90:
        warnings.append(f"分段覆盖 {covered:.1f}s / 全片 {dur_total:.1f}s（未覆盖超 10%），请核对起止时间。")
    return rows, warnings


def _read_mono_rms_windows(wav_path: Path, win_s: float = 0.5) -> np.ndarray | None:
    if not wav_path.is_file():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            if sw != 2 or sr <= 0:
                return None
            raw = wf.readframes(wf.getnframes())
    except (OSError, wave.Error):
        return None
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    hop = max(1, int(sr * win_s))
    n_frames = len(arr) // hop
    if n_frames <= 0:
        return None
    frames = arr[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms)


def measure_music_ducking(
    run_dir: Path,
    breakdown: dict[str, Any],
    *,
    win_s: float = 0.5,
) -> dict[str, Any]:
    """Measure BGM level difference (dB) on 0.5s windows when vocals are active vs solo music."""
    music_wav = run_dir / "rea" / "stems" / "music.wav"
    vocals_wav = run_dir / "rea" / "stems" / "vocals.wav"
    if not music_wav.is_file() or not vocals_wav.is_file():
        return {
            "measured": False,
            "reason": "未生成 stems/vocals.wav 或 stems/music.wav，无法实测配乐让位分贝差。",
            "music_with_voice_db": None,
            "music_without_voice_db": None,
            "ducking_db": None,
            "voice_seconds": 0.0,
            "solo_music_seconds": 0.0,
            "low_sample_warning": False,
        }

    mus_db = _read_mono_rms_windows(music_wav, win_s=win_s)
    voc_db = _read_mono_rms_windows(vocals_wav, win_s=win_s)
    if mus_db is None or voc_db is None:
        return {
            "measured": False,
            "reason": "分轨 WAV 读取失败，无法实测配乐让位分贝差。",
            "music_with_voice_db": None,
            "music_without_voice_db": None,
            "ducking_db": None,
            "voice_seconds": 0.0,
            "solo_music_seconds": 0.0,
            "low_sample_warning": False,
        }

    n_f = min(len(mus_db), len(voc_db))
    mus_db = mus_db[:n_f]
    voc_db = voc_db[:n_f]
    t_arr = np.arange(n_f, dtype=np.float32) * win_s
    music_segs = list(((breakdown.get("audio") or {}).get("music") or {}).get("segments") or [])

    if music_segs:
        in_music = np.zeros(n_f, dtype=bool)
        for seg in music_segs:
            if isinstance(seg, (list, tuple)) and len(seg) >= 2:
                in_music |= (t_arr >= float(seg[0])) & (t_arr <= float(seg[1]))
        in_music &= mus_db > -60.0
    else:
        in_music = mus_db > -55.0

    in_voice = voc_db > -38.0
    with_v = mus_db[in_music & in_voice]
    no_v = mus_db[in_music & (~in_voice)]
    voice_sec = round(len(with_v) * win_s, 1)
    solo_sec = round(len(no_v) * win_s, 1)

    if len(with_v) < 2 or len(no_v) < 2:
        return {
            "measured": False,
            "reason": f"有效配乐段内纯配乐无人声样本仅 {solo_sec}s，样本过少无法稳定估计让位差值。",
            "music_with_voice_db": round(float(np.mean(with_v)), 1) if len(with_v) else None,
            "music_without_voice_db": round(float(np.mean(no_v)), 1) if len(no_v) else None,
            "ducking_db": None,
            "voice_seconds": voice_sec,
            "solo_music_seconds": solo_sec,
            "low_sample_warning": True,
        }

    mv = round(float(np.mean(with_v)), 1)
    mn = round(float(np.mean(no_v)), 1)
    return {
        "measured": True,
        "window_s": win_s,
        "music_with_voice_db": mv,
        "music_without_voice_db": mn,
        "ducking_db": round(mn - mv, 1),
        "voice_frames": len(with_v),
        "solo_music_frames": len(no_v),
        "voice_seconds": voice_sec,
        "solo_music_seconds": solo_sec,
        "low_sample_warning": solo_sec < 20.0,
    }


def _interval_union_ratio(anchors: list[float], tol: float, duration: float) -> float:
    if not anchors or duration <= 0.0:
        return 0.0
    ivs = sorted((max(0.0, a - tol), min(duration, a + tol)) for a in anchors)
    cov = 0.0
    ca, cb = ivs[0]
    for a, b in ivs[1:]:
        if a <= cb:
            cb = max(cb, b)
        else:
            cov += max(0.0, cb - ca)
            ca, cb = a, b
    cov += max(0.0, cb - ca)
    return round(min(1.0, cov / max(0.1, duration)), 3)


def measure_motion_speech_sync(
    visual_events: dict[str, Any],
    words: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    duration: float,
    *,
    word_tol_s: float = 0.15,
    sentence_tol_s: float = 0.30,
) -> dict[str, Any]:
    """Compare visual-change alignment against BOTH sentence starts and word starts vs exact random baselines."""
    all_kfs = list(visual_events["keyframes"])
    change_kfs = [k for k in all_kfs if k.get("role") != "first"]
    if not change_kfs or (not words and not segments):
        return {
            "measured": False,
            "word_sync": None,
            "sentence_sync": None,
            "verdict": "缺少口播时间戳或画面变化关键帧，无法评估音画同步规律。",
            "examples": [],
        }

    # 1. Word-level sync (±0.15s and ±0.05s) vs random baseline
    word_starts = [float(w["start"]) for w in words]
    word_sync: dict[str, Any] = {}
    if word_starts:
        w_arr = np.array(word_starts, dtype=np.float64)
        for key, tol in (("tol_0_15s", word_tol_s), ("tol_0_05s", 0.05)):
            hits = sum(1 for kf in change_kfs if float(np.min(np.abs(w_arr - float(kf["t"])))) <= tol)
            meas = round(hits / len(change_kfs), 3)
            rand = _interval_union_ratio(word_starts, tol, duration)
            word_sync[key] = {
                "tolerance_s": tol,
                "hits": hits,
                "total": len(change_kfs),
                "measured_ratio": meas,
                "random_ratio": rand,
                "lift_pct": round((meas - rand) * 100.0, 1),
            }

    # 2. Sentence-start sync (±0.30s) vs random baseline + representative sentence examples
    seg_rows: list[tuple[float, str]] = [
        (float(s.get("start") or 0.0), str(s.get("text") or "").strip())
        for s in segments
        if str(s.get("text") or "").strip()
    ]
    seg_starts: list[float] = [s[0] for s in seg_rows]
    sentence_sync: dict[str, Any] = {}
    examples: list[dict[str, Any]] = []

    if seg_starts:
        s_arr = np.array(seg_starts, dtype=np.float64)
        matched_sents: list[dict[str, Any]] = []
        for kf in change_kfs:
            t = float(kf["t"])
            diffs = np.abs(s_arr - t)
            best_i = int(np.argmin(diffs))
            best_d = float(diffs[best_i])
            if best_d <= sentence_tol_s:
                seg_t0, seg_txt = seg_rows[best_i]
                matched_sents.append(
                    {
                        "t": t,
                        "time_label": format_mmss_tenth(t),
                        "frame": kf.get("frame"),
                        "shot_index": kf.get("shot_index"),
                        "sentence_cue": _short_cue(seg_txt, 8),
                        "sentence_start": round(seg_t0, 2),
                        "offset_s": round(t - seg_t0, 3),
                        "abs_offset_s": round(best_d, 3),
                        "first_frame": kf.get("first_frame"),
                    }
                )
        meas_s = round(len(matched_sents) / len(change_kfs), 3)
        rand_s = _interval_union_ratio(seg_starts, sentence_tol_s, duration)
        sentence_sync = {
            "tolerance_s": sentence_tol_s,
            "hits": len(matched_sents),
            "total": len(change_kfs),
            "measured_ratio": meas_s,
            "random_ratio": rand_s,
            "lift_pct": round((meas_s - rand_s) * 100.0, 1),
        }

        # Pick 5 crisp sentence-aligned examples spread cleanly across the video.
        pool_sorted = sorted(matched_sents, key=lambda x: (x["abs_offset_s"], x["t"]))
        bucket_span = max(3.0, duration / 6.0)
        used_shots: set[int] = set()
        used_buckets: set[int] = set()
        for item in pool_sorted:
            bkt = int(item["t"] // bucket_span)
            si = int(item.get("shot_index") or 0)
            if si not in used_shots and bkt not in used_buckets:
                examples.append(item)
                used_shots.add(si)
                used_buckets.add(bkt)
            if len(examples) >= 5:
                break
        if len(examples) < 5:
            for item in pool_sorted:
                if item not in examples and int(item.get("shot_index") or 0) not in used_shots:
                    examples.append(item)
                    used_shots.add(int(item.get("shot_index") or 0))
                if len(examples) >= 5:
                    break
        if len(examples) < 5:
            for item in pool_sorted:
                if item not in examples:
                    examples.append(item)
                if len(examples) >= 5:
                    break
        examples.sort(key=lambda x: x["t"])

    s_lift = float(sentence_sync.get("lift_pct") or 0.0)
    w_lift = float((word_sync.get("tol_0_15s") or {}).get("lift_pct") or 0.0)
    if s_lift >= 4.0 and w_lift <= 1.0:
        verdict = (
            f"这条视频**没有逐字卡点**（字级 ±0.15s 实测低于随机基线 {w_lift:+.1f} 百分点）；"
            f"真正成立的规律是**画面跟着句子开头换**（句首 ±{sentence_tol_s}s 实测高于随机 {s_lift:+.1f} 百分点，排动效按句换画面即可，无需逐字卡）。"
        )
    elif w_lift >= 5.0:
        verdict = f"存在明显的字级卡点（±0.15s 实测高于随机基线 {w_lift:+.1f} 百分点）。"
    elif s_lift >= 4.0:
        verdict = f"画面变化明显对齐句子开头（句首 ±{sentence_tol_s}s 高于随机基线 {s_lift:+.1f} 百分点）。"
    else:
        verdict = "画面变化与口播字/句起始均无高于随机基线的强锁定关系（偏视觉自主推进）。"

    return {
        "measured": True,
        "word_sync": word_sync,
        "sentence_sync": sentence_sync,
        "verdict": verdict,
        "examples": examples,
        # Backward-compatible convenience field
        "change_sync_ratio": (word_sync.get("tol_0_15s") or {}).get("measured_ratio", 0.0),
    }


def measure_motion_word_sync(
    visual_events: dict[str, Any],
    words: list[dict[str, Any]],
    duration: float,
    *,
    tolerance_s: float = 0.15,
    segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Backward-compatible wrapper around `measure_motion_speech_sync`."""
    seg_list = segments if segments is not None else [{"start": w["start"], "text": w["word"]} for w in words]
    return measure_motion_speech_sync(visual_events, words, seg_list, duration, word_tol_s=tolerance_s)


def extract_four_layer_measurements(
    run_dir: Path,
    breakdown: dict[str, Any],
    asset_pack: dict[str, Any],
    scenes_data: dict[str, Any] | None,
    text_events: list[dict[str, Any]],
    visual_events: dict[str, Any],
    words: list[dict[str, Any]],
    *,
    segments: list[dict[str, Any]] | None = None,
    text_dedup_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble measured production signals across all 4 layers (画面 / 文本 / 声音 / 动效)."""
    shots = list(asset_pack.get("shots") or [])
    audio = asset_pack.get("audio_profile") or {}
    duration = float((asset_pack.get("pacing_profile") or {}).get("total_duration") or audio.get("duration") or 1.0)
    has_review = bool((asset_pack.get("provenance") or {}).get("has_agent_review"))

    # 1. Visual layer: shot types, scene grounds, palette hexes
    mix_src = (
        (asset_pack.get("pacing_profile") or {}).get("reviewed_production_mix")
        if has_review
        else (asset_pack.get("pacing_profile") or {}).get("signal_production_mix")
    ) or []

    grounds: dict[str, int] = {}
    palette_weights: dict[str, float] = {}
    scene_count = 0
    glow_count = 0
    motion_zoom = 0
    motion_pan = 0
    motion_static = 0
    if scenes_data and isinstance(scenes_data.get("scenes"), list):
        scene_count = len(scenes_data["scenes"])
        for sc in scenes_data["scenes"]:
            meas = sc.get("measure") or {}
            g = str(meas.get("ground") or "").strip().lower()
            if g:
                grounds[g] = grounds.get(g, 0) + 1
            if meas.get("glow"):
                glow_count += 1
            for col in meas.get("colours") or []:
                hx = str(col.get("hex") or "").strip().lower()
                sh = float(col.get("share") or 0.0)
                if hx:
                    palette_weights[hx] = palette_weights.get(hx, 0.0) + sh
            mot = sc.get("motion") or {}
            zm = abs(float(mot.get("zoom") or 0.0))
            pan = mot.get("pan") or [0.0, 0.0]
            pm = max(abs(float(pan[0])), abs(float(pan[1]))) if isinstance(pan, list) and len(pan) >= 2 else 0.0
            if zm >= 0.002:
                motion_zoom += 1
            elif pm >= 0.002:
                motion_pan += 1
            else:
                motion_static += 1

    top_grounds = [k for k, _ in sorted(grounds.items(), key=lambda kv: kv[1], reverse=True)[:5]]
    top_palette = [
        {"hex": k, "weight": round(v / max(1, scene_count), 3)}
        for k, v in sorted(palette_weights.items(), key=lambda kv: kv[1], reverse=True)[:8]
    ]

    # 2. Text layer: hierarchy by kind_zh, bands, fills, anim_in / anim_out
    by_kind: dict[str, dict[str, Any]] = {}
    anim_in_counts: dict[str, int] = {}
    anim_out_counts: dict[str, int] = {}
    for ev in text_events:
        kz = str(ev.get("kind_zh") or "文字标注")
        bucket = by_kind.setdefault(kz, {"count": 0, "bands": {}, "fills": {}, "styles": []})
        bucket["count"] += 1
        b = str(ev.get("band") or "middle")
        bucket["bands"][b] = bucket["bands"].get(b, 0) + 1
        fl = str(ev.get("fill") or "").strip()
        if fl:
            bucket["fills"][fl] = bucket["fills"].get(fl, 0) + 1
        stz = str(ev.get("style_zh") or "").strip()
        if stz and len(bucket["styles"]) < 3 and stz not in bucket["styles"]:
            bucket["styles"].append(stz)
        ai = str(ev.get("anim_in") or "").strip()
        ao = str(ev.get("anim_out") or "").strip()
        if ai:
            anim_in_counts[ai] = anim_in_counts.get(ai, 0) + 1
        if ao:
            anim_out_counts[ao] = anim_out_counts.get(ao, 0) + 1

    # 3. Sound layer: voice / music / SFX shares + ducking + SFX groups/triggers
    rea_audio = breakdown.get("audio") or {}
    voice_segs = list((rea_audio.get("voice") or {}).get("segments") or [])
    voice_dur = sum(max(0.0, float(s[1]) - float(s[0])) for s in voice_segs if isinstance(s, (list, tuple)) and len(s) >= 2)
    if voice_dur <= 0.0:
        voice_dur = float(((asset_pack.get("copywriting_pack") or {}).get("segment_count") or 0) > 0 and sum(
            max(0.0, float(s["end"]) - float(s["start"]))
            for s in ((asset_pack.get("copywriting_pack") or {}).get("timestamped_lines") or [])
        ))
    music_segs = list((rea_audio.get("music") or {}).get("segments") or [])
    music_dur = sum(max(0.0, float(s[1]) - float(s[0])) for s in music_segs if isinstance(s, (list, tuple)) and len(s) >= 2)

    sfx_events = list((rea_audio.get("sfx") or {}).get("events") or [])
    sfx_by_type: dict[str, int] = {}
    sfx_triggers: dict[str, int] = {}
    for ev in sfx_events:
        st = str(ev.get("type") or "other")
        sfx_by_type[st] = sfx_by_type.get(st, 0) + 1
        on_what = str((ev.get("on") or {}).get("what") or ("画面卡点" if ev.get("sync_with_visual") else "未绑定固定画面"))
        sfx_triggers[on_what] = sfx_triggers.get(on_what, 0) + 1

    ducking = measure_music_ducking(run_dir, breakdown)

    # 4. Motion layer: transitions, camera moves, scene motion, motion-word sync
    trans_counts: dict[str, int] = {}
    cam_counts: dict[str, int] = {}
    for s in shots:
        tr = str(s.get("transition_in") or "cut")
        trans_counts[tr] = trans_counts.get(tr, 0) + 1
        cm = str(s.get("camera_support") or "fixed")
        cam_counts[cm] = cam_counts.get(cm, 0) + 1

    speech_sync = measure_motion_speech_sync(
        visual_events,
        words,
        list(segments or []),
        duration,
    )

    return {
        "visual": {
            "review_applied": has_review,
            "production_mix": mix_src,
            "rendered_scene_count": scene_count,
            "glow_scene_count": glow_count,
            "top_grounds": top_grounds,
            "top_palette": top_palette,
        },
        "text": {
            "total_cues": len(text_events),
            "dedup_stats": dict(text_dedup_stats or {"raw_fragments": len(text_events), "hud_collapsed": 0, "merged_count": len(text_events)}),
            "by_kind": by_kind,
            "anim_in_counts": anim_in_counts,
            "anim_out_counts": anim_out_counts,
            "packaging_summary_lines": list((asset_pack.get("packaging_pack") or {}).get("summary_lines") or []),
            "has_overlays_ass": (run_dir / "rea" / "packaging" / "overlays.ass").is_file(),
        },
        "sound": {
            "duration_s": round(duration, 1),
            "voice_ratio_pct": round(min(100.0, (voice_dur / max(0.1, duration)) * 100.0), 1),
            "music_ratio_pct": round(min(100.0, (music_dur / max(0.1, duration)) * 100.0), 1),
            "music_seconds": round(music_dur, 1),
            "music_ratio_basis": "有效配乐段 audio.music.segments 合并总时长 / 全片时长（与节奏谱靛蓝带及分节表同口径）",
            "tempo_bpm": audio.get("tempo_bpm"),
            "musical_key": audio.get("musical_key"),
            "sfx_count": len(sfx_events),
            "sfx_by_type": sfx_by_type,
            "sfx_triggers": sfx_triggers,
            "ducking": ducking,
            "has_sound_md": (run_dir / "rea" / "video" / "sound.md").is_file(),
        },
        "motion": {
            "transitions": trans_counts,
            "camera_support": cam_counts,
            "scene_motion": {"zoom": motion_zoom, "pan": motion_pan, "static": motion_static},
            "anim_in_counts": anim_in_counts,
            "anim_out_counts": anim_out_counts,
            "speech_sync": speech_sync,
            "word_sync": speech_sync,
        },
    }


def _is_first_person_judgment(text: str) -> tuple[bool, str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return False, ""
    for kw in _FIRST_PERSON_JUDGMENT_PATTERNS:
        if kw in cleaned:
            return True, kw
    if cleaned.startswith("我") and len(_clean_chars(cleaned)) >= 4:
        return True, cleaned[:4] + "…"
    return False, ""


def compute_human_feel_appendix(
    prosody_lines: list[dict[str, Any]],
    duration: float,
    *,
    pitch_measured: bool = False,
    pitch_warning: str | None = None,
) -> dict[str, Any]:
    """Compute P1-5 #6 objective human-feel & prosody appendix metrics."""
    n = len(prosody_lines)
    if n == 0:
        return {
            "has_speech": False,
            "segment_count": 0,
            "pitch_measured": pitch_measured,
            "pitch_warning": pitch_warning or "本片无口播。",
        }

    clause_lens: list[int] = []
    judgments: list[dict[str, Any]] = []
    numbers: list[str] = []
    intros: list[dict[str, Any]] = []
    rate_rows: list[dict[str, Any]] = []
    pause_rows: list[dict[str, Any]] = []
    range_sts: list[float] = []
    f0s: list[float] = []

    for row in prosody_lines:
        txt = str(row.get("text") or "").strip()
        start_s = float(row.get("start") or 0.0)
        end_s = float(row.get("end") or start_s)
        dur = max(0.0, end_s - start_s)
        for part in re.split(r"[。！？!?，,]+", txt):
            cnt = count_spoken_units(part)
            if cnt > 0:
                clause_lens.append(cnt)

        is_j, kw = _is_first_person_judgment(txt)
        if is_j:
            judgments.append({"time": format_mmss(start_s), "cue": kw})
        numbers.extend(_ARABIC_NUM_RE.findall(txt))
        m_i = _SELF_INTRO_RE.search(txt)
        if m_i:
            intros.append({"time": format_mmss(start_s), "start_s": round(start_s, 1), "matched": m_i.group(0)})

        p = row.get("prosody") or {}
        rate = p.get("rate")
        clen = len(_clean_chars(txt))
        if isinstance(rate, (int, float)) and rate > 0 and dur >= 0.45 and clen >= 3:
            rate_rows.append(
                {"time": format_mmss(start_s), "start_s": round(start_s, 1), "rate": round(float(rate), 1), "cue": _short_cue(txt, 7)}
            )
        if isinstance(p.get("range_st"), (int, float)):
            range_sts.append(float(p["range_st"]))
        if isinstance(p.get("f0_hz"), (int, float)):
            f0s.append(float(p["f0_hz"]))

        pb = row.get("pause_before_s")
        if isinstance(pb, (int, float)) and pb > 0.0:
            pause_rows.append({"time": format_mmss(start_s), "start_s": round(start_s, 1), "pause_before_s": round(float(pb), 2), "cue": _short_cue(txt, 7)})

    in_5_15 = sum(1 for x in clause_lens if 5 <= x <= 15)
    rates = [r["rate"] for r in rate_rows]
    dur_min = max(0.05, duration / 60.0)
    return {
        "has_speech": True,
        "segment_count": n,
        "clause_count": len(clause_lens),
        "pitch_measured": pitch_measured,
        "pitch_warning": pitch_warning,
        "sentence_chars": {
            "median": round(float(statistics.median(clause_lens)), 1) if clause_lens else 0.0,
            "mean": round(sum(clause_lens) / len(clause_lens), 1) if clause_lens else 0.0,
            "in_5_15_count": in_5_15,
            "in_5_15_ratio": round(in_5_15 / max(1, len(clause_lens)), 3),
        },
        "first_person_judgments": {"count": len(judgments), "ratio": round(len(judgments) / n, 3), "samples": judgments[:6]},
        "numbers": {"count": len(numbers), "per_minute": round(len(numbers) / dur_min, 1), "tokens": list(dict.fromkeys(numbers))[:16]},
        "self_intro": {"found": len(intros) > 0, "matches": intros[:3]},
        "prosody_summary": {
            "rate_median": round(float(statistics.median(rates)), 1) if rates else None,
            "rate_mean": round(sum(rates) / len(rates), 1) if rates else None,
            "pause_ge_0_5s_count": sum(1 for r in pause_rows if r["pause_before_s"] >= 0.5),
            "max_pause_s": round(max((r["pause_before_s"] for r in pause_rows), default=0.0), 2),
            "range_st_median": round(float(statistics.median(range_sts)), 1) if (pitch_measured and range_sts) else None,
            "f0_median_hz": round(float(statistics.median(f0s)), 1) if (pitch_measured and f0s) else None,
        },
        "fastest_5": sorted(rate_rows, key=lambda r: (-r["rate"], r["start_s"]))[:5],
        "slowest_5": sorted(rate_rows, key=lambda r: (r["rate"], r["start_s"]))[:5],
        "longest_pauses_5": sorted(pause_rows, key=lambda r: (-r["pause_before_s"], r["start_s"]))[:5],
    }


def _unused_production_labels_ref() -> int:
    return len(PRODUCTION_LABEL_ZH)
