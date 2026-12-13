"""v2.0 Performance Forensics, Multi-Modal Association Graph, and 10-Track Rhythm Engine.

Separates deterministic tool measurements (`source: "tool_measured"`) cleanly from any editorial
judgment. Every cross-modal alignment metric uses seeded circular time-shift permutation testing
so natural event clustering is preserved and causation is never claimed.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from video_rea_studio.analyzer import PRODUCTION_LABEL_ZH
from video_rea_studio.rhythm_engine import (
    _clean_chars,
    _read_mono_rms_windows,
    _short_cue,
    extract_text_events,
    extract_visual_events,
    extract_word_timeline,
    format_mmss,
    measure_music_ducking,
)
from video_rea_studio.v2_schema import (
    CV_FEATURE_REGISTRY_V2,
    SCHEMA_VERSION,
    TRACK_REGISTRY_V2,
    make_interval,
    scoped_id,
)


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _load_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _compact_aspect_dict(raw: Any) -> dict[str, Any]:
    """Keep scalar/short-list aspect fields while excluding large vector signatures."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, list) and len(v) > 8:
            continue
        if isinstance(v, float):
            out[k] = round(v, 4) if math.isfinite(v) else None
        elif isinstance(v, (int, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, list):
            out[k] = [round(x, 4) if isinstance(x, float) and math.isfinite(x) else x for x in v]
    return out


def _summarize_scene_track(track: Any) -> dict[str, Any] | None:
    """Summarize a `frames/scenes.json` per-frame centroid/area track."""
    if not isinstance(track, list) or not track:
        return None
    valid: list[list[float]] = []
    for row in track:
        if isinstance(row, (list, tuple)) and len(row) >= 3:
            nums = [_safe_float(x) for x in row]
            if nums[0] is not None and nums[1] is not None and nums[2] is not None:
                valid.append([float(x) if x is not None else 0.0 for x in nums])
    if not valid:
        return None
    first = valid[0]
    last = valid[-1]
    dx = last[1] - first[1]
    dy = last[2] - first[2]
    disp = math.hypot(dx, dy)
    area_start = round(first[4], 4) if len(first) >= 5 else None
    area_end = round(last[4], 4) if len(last) >= 5 else None
    area_delta = (
        round(area_end - area_start, 4)
        if area_start is not None and area_end is not None
        else None
    )
    return {
        "sample_count": len(valid),
        "start_center": [round(first[1], 4), round(first[2], 4)],
        "end_center": [round(last[1], 4), round(last[2], 4)],
        "displacement": round(disp, 4),
        "area_start": area_start,
        "area_end": area_end,
        "area_delta": area_delta,
    }


def _extract_shot_transition(
    shot: dict[str, Any],
    idx: int,
    start_s: float,
) -> dict[str, Any]:
    tr_obj = shot.get("transition")
    tr_in_raw = shot.get("transition_in")
    boundary_score = _safe_float(shot.get("boundary_score"))

    if isinstance(tr_obj, dict) and tr_obj.get("type"):
        tr_type = str(tr_obj["type"]).strip()
    elif isinstance(tr_in_raw, dict) and tr_in_raw.get("type"):
        tr_type = str(tr_in_raw["type"]).strip()
    elif isinstance(tr_in_raw, str) and tr_in_raw.strip():
        tr_type = tr_in_raw.strip()
    else:
        tr_type = "start" if idx == 1 else "cut"

    tr_start = start_s
    tr_end = start_s
    method = "rea_shot_boundary"

    span_src = tr_obj if isinstance(tr_obj, dict) else (tr_in_raw if isinstance(tr_in_raw, dict) else None)
    if span_src is not None:
        s_val = _safe_float(span_src.get("start"))
        e_val = _safe_float(span_src.get("end"))
        d_val = _safe_float(span_src.get("duration"))
        if s_val is not None:
            tr_start = max(0.0, s_val)
            if e_val is not None:
                tr_end = max(tr_start, e_val)
            elif d_val is not None and d_val >= 0.0:
                tr_end = tr_start + d_val
            else:
                tr_end = tr_start
            method = "rea_transition_span"
        elif d_val is not None and d_val > 0.0:
            tr_start = max(0.0, start_s - 0.5 * d_val)
            tr_end = tr_start + d_val
            method = "rea_transition_duration"

    return {
        "type": tr_type,
        "interval": make_interval(tr_start, tr_end),
        "boundary_score": round(boundary_score, 4) if boundary_score is not None else None,
        "method": method,
    }


def compute_shift_permutation_association(
    source_times: list[float],
    target_times: list[float],
    *,
    duration_s: float,
    window_s: float,
    n_perm: int = 200,
    seed: int = 42,
    source_labels: list[str] | None = None,
    target_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Test temporal association via circular time-shift permutation preserving event clustering.

    Measures the fraction of `source_times` that fall within `±window_s` of any `target_times`,
    and compares against `n_perm` circularly shifted null realizations `(t + shift) % duration_s`.
    Reports statistical association only (never causation).
    """
    dur = float(duration_s)
    win = max(0.0, float(window_s))
    perms = max(1, int(n_perm))

    clean_src: list[tuple[float, str]] = []
    for i, t in enumerate(source_times):
        fv = _safe_float(t)
        if fv is not None:
            lbl = (
                str(source_labels[i])
                if source_labels is not None and i < len(source_labels)
                else f"src@{format_mmss(fv)}"
            )
            clean_src.append((max(0.0, fv), lbl))

    clean_tgt: list[tuple[float, str]] = []
    for i, t in enumerate(target_times):
        fv = _safe_float(t)
        if fv is not None:
            lbl = (
                str(target_labels[i])
                if target_labels is not None and i < len(target_labels)
                else f"tgt@{format_mmss(fv)}"
            )
            clean_tgt.append((max(0.0, fv), lbl))

    sample_n = len(clean_src)
    target_n = len(clean_tgt)
    if dur <= 0.0 or sample_n == 0 or target_n == 0:
        return {
            "relation_type": "association",
            "source": "tool_measured",
            "method": "circular_shift_permutation",
            "window_s": round(win, 3),
            "n_perm": perms,
            "sample_n": sample_n,
            "target_n": target_n,
            "measured_hits": 0,
            "measured_rate": 0.0,
            "baseline_mean": 0.0,
            "baseline_std": 0.0,
            "excess_pct": 0.0,
            "z_score": 0.0,
            "p_empirical": 1.0,
            "p_adjusted": 1.0,
            "p_raw": 1.0,
            "statistically_elevated": False,
            "examples": [],
        }

    # Sort target arrays for fast O(N log M) nearest-neighbor search.
    clean_tgt.sort(key=lambda item: item[0])
    src_arr = np.array([item[0] for item in clean_src], dtype=np.float64)
    tgt_arr = np.array([item[0] for item in clean_tgt], dtype=np.float64)

    # Measured alignment & matched example candidates.
    idx_meas = np.searchsorted(tgt_arr, src_arr)
    idx_r = np.clip(idx_meas, 0, target_n - 1)
    idx_l = np.clip(idx_meas - 1, 0, target_n - 1)
    dist_r = np.abs(src_arr - tgt_arr[idx_r])
    dist_l = np.abs(src_arr - tgt_arr[idx_l])
    use_l = dist_l <= dist_r
    best_tgt_idx = np.where(use_l, idx_l, idx_r)
    best_dist = np.where(use_l, dist_l, dist_r)

    hit_mask = best_dist <= (win + 1e-12)
    measured_hits = int(np.sum(hit_mask))
    raw_measured = measured_hits / float(sample_n)

    # Seeded circular time-shift permutations uniformly over the full [0, duration_s) circle.
    rng = np.random.default_rng(seed)
    shifts = rng.uniform(0.0, dur, size=(perms, 1))

    shifted = np.mod(src_arr[None, :] + shifts, dur)
    p_idx = np.searchsorted(tgt_arr, shifted)
    p_r = np.clip(p_idx, 0, target_n - 1)
    p_l = np.clip(p_idx - 1, 0, target_n - 1)
    p_dist = np.minimum(np.abs(shifted - tgt_arr[p_r]), np.abs(shifted - tgt_arr[p_l]))
    perm_rates = np.mean(p_dist <= (win + 1e-12), axis=1)

    raw_base_mean = float(np.mean(perm_rates))
    raw_base_std = float(np.std(perm_rates, ddof=1)) if perms > 1 else 0.0
    excess_pct = round((raw_measured - raw_base_mean) * 100.0, 1)

    if raw_base_std > 1e-9:
        z_score = round((raw_measured - raw_base_mean) / raw_base_std, 2)
    else:
        diff = raw_measured - raw_base_mean
        if abs(diff) <= 1e-9:
            z_score = 0.0
        else:
            p0 = min(1.0 - 1e-4, max(raw_base_mean, 1.0 / (perms * sample_n + 2.0)))
            fallback_std = math.sqrt(p0 * (1.0 - p0) / max(1, sample_n))
            z_raw = diff / max(1e-6, fallback_std)
            z_score = round(max(-12.0, min(12.0, z_raw)), 2)

    ge_count = int(np.sum(perm_rates >= raw_measured - 1e-12))
    p_raw = float((ge_count + 1) / (perms + 1))
    p_empirical = round(p_raw, 4)
    statistically_elevated = bool(
        sample_n >= 5
        and target_n >= 1
        and excess_pct >= 5.0
        and z_score >= 1.96
        and p_raw <= 0.05
    )

    # Pick up to 5 concrete examples spread across the timeline.
    matched_rows: list[dict[str, Any]] = []
    for i in range(sample_n):
        if bool(hit_mask[i]):
            ti = int(best_tgt_idx[i])
            st, slbl = clean_src[i]
            tt, tlbl = clean_tgt[ti]
            matched_rows.append(
                {
                    "source_t": round(st, 3),
                    "target_t": round(tt, 3),
                    "delta_s": round(st - tt, 3),
                    "source_label": slbl,
                    "target_label": tlbl,
                }
            )
    matched_rows.sort(key=lambda r: (abs(float(r["delta_s"])), float(r["source_t"])))
    examples: list[dict[str, Any]] = []
    bucket_span = max(3.0, dur / 6.0)
    used_buckets: set[int] = set()
    for row in matched_rows:
        bkt = int(float(row["source_t"]) // bucket_span)
        if bkt not in used_buckets:
            examples.append(row)
            used_buckets.add(bkt)
        if len(examples) >= 5:
            break
    if len(examples) < 5:
        for row in matched_rows:
            if row not in examples:
                examples.append(row)
            if len(examples) >= 5:
                break
    examples.sort(key=lambda r: float(r["source_t"]))

    return {
        "relation_type": "association",
        "source": "tool_measured",
        "method": "circular_shift_permutation",
        "window_s": round(win, 3),
        "n_perm": perms,
        "sample_n": sample_n,
        "target_n": target_n,
        "measured_hits": measured_hits,
        "measured_rate": round(raw_measured, 4),
        "baseline_mean": round(raw_base_mean, 4),
        "baseline_std": round(raw_base_std, 4),
        "excess_pct": excess_pct,
        "z_score": z_score,
        "p_empirical": p_empirical,
        "p_adjusted": p_empirical,
        "p_raw": p_raw,
        "statistically_elevated": statistically_elevated,
        "examples": examples,
    }


def _apply_benjamini_hochberg(assoc_dicts: list[dict[str, Any]]) -> int:
    """Apply Benjamini-Hochberg FDR adjustment across all tested pairs (sample_n >= 5, target_n >= 1)."""
    tested: list[tuple[float, int, dict[str, Any]]] = []
    for idx, item in enumerate(assoc_dicts):
        sample_n = int(item.get("sample_n") or 0)
        target_n = int(item.get("target_n") or 0)
        raw_p_val = item.get("p_raw")
        p_raw = float(raw_p_val if raw_p_val is not None else item.get("p_empirical", 1.0))
        if sample_n >= 5 and target_n >= 1:
            tested.append((p_raw, idx, item))
        else:
            item["p_adjusted"] = round(min(1.0, max(0.0, p_raw)), 4)
            item["statistically_elevated"] = False

    m = len(tested)
    if m == 0:
        return 0

    tested.sort(key=lambda tup: (tup[0], tup[1]))
    adj_raw = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        p_raw = tested[rank_idx][0]
        rank = rank_idx + 1
        q_val = min(running_min, p_raw * (m / float(rank)))
        q_val = min(1.0, max(0.0, q_val))
        running_min = q_val
        adj_raw[rank_idx] = q_val

    for rank_idx, (p_raw, _, item) in enumerate(tested):
        p_adj_raw = adj_raw[rank_idx]
        item["p_adjusted"] = round(p_adj_raw, 4)
        sample_n = int(item.get("sample_n") or 0)
        target_n = int(item.get("target_n") or 0)
        excess_pct = float(item.get("excess_pct") or 0.0)
        z_score = float(item.get("z_score") or 0.0)
        item["statistically_elevated"] = bool(
            sample_n >= 5
            and target_n >= 1
            and excess_pct >= 5.0
            and z_score >= 1.96
            and p_raw <= 0.05
            and p_adj_raw <= 0.05
        )
    return m


def _build_audio_energy_curve(
    run_dir: Path,
    rea_breakdown: dict[str, Any],
    times: list[float],
    duration_s: float,
) -> list[list[float | None]]:
    """Build synchronized audio energy curve in dBFS on `times`."""
    audio = rea_breakdown.get("audio") or {}
    has_audio = audio.get("has_audio")

    wav_path = run_dir / "speech" / "audio_16k.wav"
    wav_db = _read_mono_rms_windows(wav_path, win_s=0.5)
    if wav_db is not None and len(wav_db) > 0:
        wav_times = (np.arange(len(wav_db), dtype=np.float64) + 0.5) * 0.5
        interp = np.interp(np.array(times, dtype=np.float64), wav_times, wav_db.astype(np.float64))
        return [[t, round(float(max(-100.0, min(0.0, v))), 1)] for t, v in zip(times, interp)]

    raw_ec = audio.get("energy_curve")
    if isinstance(raw_ec, list) and raw_ec:
        vals = [float(x) for x in raw_ec if _safe_float(x) is not None]
        if vals:
            arr = np.array(vals, dtype=np.float64)
            # Calibrate rea-video relative dB curves (which can exceed 0) to true dBFS using rms_dbfs.
            if float(np.max(arr)) > 0.5:
                rms_dbfs = _safe_float(audio.get("rms_dbfs"), -18.0)
                active = arr[arr > -80.0]
                ref_med = float(np.median(active)) if len(active) > 0 else float(np.median(arr))
                arr = arr - ref_med + float(rms_dbfs if rms_dbfs is not None else -18.0)
            arr = np.clip(arr, -100.0, 0.0)
            n_ec = len(arr)
            ec_step = max(0.05, duration_s / float(n_ec))
            ec_times = (np.arange(n_ec, dtype=np.float64) + 0.5) * ec_step
            interp = np.interp(np.array(times, dtype=np.float64), ec_times, arr)
            return [[t, round(float(v), 1)] for t, v in zip(times, interp)]

    if has_audio is False or not audio:
        return [[t, None] for t in times]
    return [[t, None] for t in times]


def _extract_sfx_events(
    rea_breakdown: dict[str, Any],
    timeline_data: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    sfx_node = (rea_breakdown.get("audio") or {}).get("sfx")
    if isinstance(sfx_node, dict):
        raw_sfx = list(sfx_node.get("events") or [])
    elif isinstance(sfx_node, list):
        raw_sfx = list(sfx_node)
    else:
        raw_sfx = []
    if not raw_sfx and isinstance(timeline_data, dict):
        raw_sfx = list(timeline_data.get("sfx") or [])

    out: list[dict[str, Any]] = []
    for ev in raw_sfx:
        if not isinstance(ev, dict):
            continue
        t = _safe_float(ev.get("t"))
        if t is None:
            continue
        out.append(
            {
                "t": round(max(0.0, t), 3),
                "group": str(ev["group"]).strip() if ev.get("group") else None,
                "type": str(ev.get("type") or "other").strip(),
                "on": ev.get("on"),
            }
        )
    out.sort(key=lambda item: float(item["t"]))
    return out


def _extract_stickers(
    rea_breakdown: dict[str, Any],
    timeline_data: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    raw: list[Any] = []
    if isinstance(timeline_data, dict) and isinstance(timeline_data.get("stickers"), list):
        raw.extend(timeline_data["stickers"])
    pkg_stickers = (rea_breakdown.get("packaging") or {}).get("stickers")
    if isinstance(pkg_stickers, list):
        raw.extend(pkg_stickers)

    seen: set[tuple[str, float]] = set()
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        t0 = _safe_float(item.get("t0") if item.get("t0") is not None else item.get("start"))
        if t0 is None:
            continue
        sid = str(item.get("id") or f"sticker_{len(out) + 1:02d}")
        key = (sid, round(t0, 2))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "id": sid,
                "t0": round(max(0.0, t0), 3),
                "kind": str(item.get("kind_zh") or item.get("kind") or "sticker"),
            }
        )
    out.sort(key=lambda item: float(item["t0"]))
    return out


def _extract_prosody_peaks(
    prosody_lines: list[dict[str, Any]],
) -> tuple[list[float], list[str]]:
    if not prosody_lines:
        return [], []

    f0_vals: list[float] = []
    rate_vals: list[float] = []
    for row in prosody_lines:
        p = row.get("prosody") or {}
        f0 = _safe_float(p.get("f0_hz"))
        rate = _safe_float(p.get("rate"))
        if f0 is not None and f0 > 0.0:
            f0_vals.append(f0)
        if rate is not None and rate > 0.0:
            rate_vals.append(rate)

    f0_mean = float(np.mean(f0_vals)) if len(f0_vals) >= 3 else None
    f0_std = float(np.std(f0_vals, ddof=1)) if len(f0_vals) >= 3 else 0.0
    rate_mean = float(np.mean(rate_vals)) if len(rate_vals) >= 3 else None
    rate_std = float(np.std(rate_vals, ddof=1)) if len(rate_vals) >= 3 else 0.0

    peak_times: list[float] = []
    peak_labels: list[str] = []
    for row in prosody_lines:
        t0 = _safe_float(row.get("start"), 0.0)
        if t0 is None:
            continue
        p = row.get("prosody") or {}
        reasons: list[str] = []

        f0 = _safe_float(p.get("f0_hz"))
        if f0 is not None and f0_mean is not None and f0_std > 1e-6 and (f0 - f0_mean) / f0_std >= 1.0:
            reasons.append("f0")

        rate = _safe_float(p.get("rate"))
        if (
            rate is not None
            and rate_mean is not None
            and rate_std > 1e-6
            and (rate - rate_mean) / rate_std >= 1.0
        ):
            reasons.append("rate")

        lvl_rel = _safe_float(p.get("level_rel"))
        if lvl_rel is not None and lvl_rel >= 3.0:
            reasons.append("loudness")

        rng_rel = _safe_float(p.get("range_rel_st"))
        if rng_rel is not None and rng_rel >= 3.0:
            reasons.append("range")

        if reasons:
            peak_times.append(round(max(0.0, t0), 3))
            cue = _short_cue(str(row.get("text") or ""), 8)
            peak_labels.append(f"{'+'.join(reasons)}:{cue}")

    return peak_times, peak_labels


def _summarize_text_motion_report(report: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(report, dict) or not report:
        return {
            "available": False,
            "method": "not_run",
            "status": "not_run",
            "eligible_count": 0,
            "decoded_count": 0,
            "decoded_coverage": 0.0,
            "classified_count": 0,
            "classified_coverage": 0.0,
            "tracked_count": 0,
            "coverage": 0.0,
            "track_count": 0,
        }
    raw_tracks = report.get("tracks")
    tracks: list[Any] = raw_tracks if isinstance(raw_tracks, list) else []
    tracked_count = int(report.get("tracked_count") or 0)
    coverage = float(report.get("coverage") or 0.0)
    decoded_count = int(report["decoded_count"]) if report.get("decoded_count") is not None else tracked_count
    decoded_coverage = (
        float(report["decoded_coverage"]) if report.get("decoded_coverage") is not None else coverage
    )
    classified_count = (
        int(report["classified_count"]) if report.get("classified_count") is not None else tracked_count
    )
    classified_coverage = (
        float(report["classified_coverage"]) if report.get("classified_coverage") is not None else coverage
    )
    summary: dict[str, Any] = {
        "available": True,
        "method": str(report.get("method") or "unknown"),
        "status": str(report.get("status") or "ok"),
        "eligible_count": int(report.get("eligible_count") or len(tracks)),
        "decoded_count": decoded_count,
        "decoded_coverage": decoded_coverage,
        "classified_count": classified_count,
        "classified_coverage": classified_coverage,
        "tracked_count": tracked_count,
        "coverage": coverage,
        "track_count": len(tracks) if tracks else int(report.get("track_count") or 0),
    }
    for key in (
        "burst_fps",
        "window_s",
        "summary",
        "anim_in_counts",
        "anim_out_counts",
        "motion_pattern_counts",
        "style_summary",
        "dominant_fill_colors",
        "role_counts",
        "tracks",
        "warnings",
    ):
        if key in report and report[key] is not None:
            summary[key] = report[key]
    return summary


def build_performance_timeline(
    run_dir: Path,
    rea_breakdown: dict[str, Any],
    *,
    run_envelope: dict[str, Any],
    speech_segments: list[dict[str, Any]],
    prosody_data: dict[str, Any] | None = None,
    text_events: list[dict[str, Any]] | None = None,
    text_motion_report: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build v2.0 per-shot performance forensics, AV association graph, and 10-track rhythm data."""
    media_id = str(run_envelope.get("media_id") or "m_unknown")
    fps = float(_safe_float(run_envelope.get("fps"), 30.0) or 30.0)

    shots_raw = list(rea_breakdown.get("shots") or [])
    audio = rea_breakdown.get("audio") or {}
    source_meta = rea_breakdown.get("source") or {}

    max_shot_end = max((float(_safe_float(s.get("end"), 0.0) or 0.0) for s in shots_raw), default=0.0)
    duration_s = float(
        _safe_float(run_envelope.get("duration_s"))
        or _safe_float(audio.get("duration"))
        or _safe_float(source_meta.get("duration"))
        or max_shot_end
        or 1.0
    )
    duration_s = max(0.1, duration_s)

    scenes_data = _load_json_if_exists(run_dir / "rea" / "frames" / "scenes.json")
    scenes_list: list[dict[str, Any]] = (
        list(scenes_data.get("scenes") or []) if isinstance(scenes_data, dict) else []
    )
    timeline_data = _load_json_if_exists(run_dir / "rea" / "packaging" / "timeline.json")

    if text_events is None:
        asset_pack_raw = _load_json_if_exists(run_dir / "asset_pack.json")
        resolved_text_events, _ = extract_text_events(
            run_dir,
            rea_breakdown,
            asset_pack_raw if isinstance(asset_pack_raw, dict) else {},
        )
    else:
        resolved_text_events = list(text_events)

    # -------------------------------------------------------------------------
    # 1. Per-Shot Performance Forensics
    # -------------------------------------------------------------------------
    shot_performances: list[dict[str, Any]] = []
    all_motion_events: list[dict[str, Any]] = []
    transition_counts: dict[str, int] = {}
    non_zero_tr_durations: list[float] = []
    camera_move_counts: dict[str, int] = {}
    easing_counts: dict[str, int] = {}
    slide_counts: dict[str, int] = {}

    motion_counter = 0
    for pos, sh in enumerate(shots_raw, start=1):
        idx = int(sh.get("index") or pos)
        shot_id = scoped_id(media_id, "shot", idx)
        start_s = max(0.0, float(_safe_float(sh.get("start"), 0.0) or 0.0))
        raw_end = _safe_float(sh.get("end"))
        if raw_end is None:
            raw_dur = _safe_float(sh.get("duration"), 0.0) or 0.0
            end_s = start_s + max(0.0, raw_dur)
        else:
            end_s = max(start_s, raw_end)

        start_frame = int(sh["start_frame"]) if isinstance(sh.get("start_frame"), int) else round(start_s * fps)
        end_frame = int(sh["end_frame"]) if isinstance(sh.get("end_frame"), int) else round(end_s * fps)

        base_info = sh.get("base") if isinstance(sh.get("base"), dict) else {}
        prod_label = str(
            base_info.get("label") or sh.get("production_label") or sh.get("label") or "unknown"
        )
        prod_label_zh = str(
            base_info.get("label_zh")
            or PRODUCTION_LABEL_ZH.get(prod_label)
            or prod_label
        )
        confidence = _safe_float(
            base_info.get("confidence") if base_info.get("confidence") is not None else sh.get("confidence")
        )

        # Transition mechanics
        transition_in = _extract_shot_transition(sh, idx, start_s)
        tr_type = str(transition_in["type"])
        transition_counts[tr_type] = transition_counts.get(tr_type, 0) + 1
        tr_dur = float(transition_in["interval"]["duration_s"])
        if tr_dur > 0.0:
            non_zero_tr_durations.append(tr_dur)

        # Camera & CV features
        aspects = _as_dict(sh.get("aspects"))
        cam_asp = _as_dict(aspects.get("camera"))
        cam_meas = _as_dict(cam_asp.get("measured"))
        cam_res = _as_dict(cam_asp.get("result"))
        raw_feats = _as_dict(sh.get("features"))

        cam_support = cam_res.get("support") or cam_meas.get("support") or raw_feats.get("camera") or "unknown"
        cam_move = cam_res.get("move") or cam_meas.get("move") or cam_meas.get("motion") or "static"
        cam_shake = _safe_float(cam_meas.get("shake"))
        cam_traj = cam_meas.get("trajectory") or raw_feats.get("camera_traj") or "static"

        move_key = str(cam_move or "static")
        camera_move_counts[move_key] = camera_move_counts.get(move_key, 0) + 1

        cv_features: dict[str, float | None] = {}
        for feat_key in CV_FEATURE_REGISTRY_V2:
            fv = _safe_float(raw_feats.get(feat_key))
            cv_features[feat_key] = round(fv, 4) if fv is not None else None

        camera_motion = {
            "support": str(cam_support),
            "support_zh": cam_res.get("support_zh"),
            "move": str(cam_move) if cam_move is not None else None,
            "shake": round(cam_shake, 4) if cam_shake is not None else None,
            "trajectory": str(cam_traj) if cam_traj is not None else None,
            "cv_features": cv_features,
        }

        # Visual craft (framing / lighting / grade)
        visual_craft: dict[str, dict[str, Any]] = {}
        for craft_key in ("framing", "lighting", "grade"):
            c_asp = _as_dict(aspects.get(craft_key))
            visual_craft[craft_key] = {
                "measured": _compact_aspect_dict(c_asp.get("measured")),
                "result": _compact_aspect_dict(c_asp.get("result")),
            }

        # Intra-shot choreography (motion.events)
        shot_motion_events: list[dict[str, Any]] = []
        raw_m_events = (sh.get("motion") or {}).get("events") if isinstance(sh.get("motion"), dict) else []
        for ev in raw_m_events or []:
            if not isinstance(ev, dict):
                continue
            motion_counter += 1
            ev_id = scoped_id(media_id, "mot", motion_counter)
            et0 = max(0.0, float(_safe_float(ev.get("t0"), start_s) or start_s))
            et1 = max(et0, float(_safe_float(ev.get("t1"), et0) or et0))
            easing = str(ev["easing"]).strip() if ev.get("easing") else None
            slide = str(ev["slide"]).strip() if ev.get("slide") else None
            if easing:
                easing_counts[easing] = easing_counts.get(easing, 0) + 1
            if slide:
                slide_counts[slide] = slide_counts.get(slide, 0) + 1
            area_val = _safe_float(ev.get("area"))
            m_item = {
                "event_id": ev_id,
                "shot_id": shot_id,
                "t0": round(et0, 3),
                "t1": round(et1, 3),
                "interval": make_interval(et0, et1),
                "box": ev.get("box"),
                "area": round(area_val, 4) if area_val is not None else None,
                "kind": ev.get("kind"),
                "easing": easing,
                "slide": slide,
                "sweep": ev.get("sweep"),
                "scale": ev.get("scale"),
                "colour": ev.get("colour"),
                "crop": ev.get("crop"),
            }
            shot_motion_events.append(m_item)
            all_motion_events.append(m_item)

        # Link matching `rea/frames/scenes.json` scenes
        linked_scenes: list[dict[str, Any]] = []
        for sc_pos, sc in enumerate(scenes_list, start=1):
            sc_shot = sc.get("shot")
            sc_s = float(_safe_float(sc.get("start"), 0.0) or 0.0)
            sc_e = max(sc_s, float(_safe_float(sc.get("end"), sc_s) or sc_s))
            matched = (sc_shot == idx) or (sc_shot is None and sc_s < end_s and sc_e > start_s)
            if not matched:
                continue
            sc_raw_id = str(sc.get("id") or f"scene_{sc_pos:02d}")
            sc_mot = _as_dict(sc.get("motion"))
            linked_scenes.append(
                {
                    "scene_id": scoped_id(media_id, "scene", sc_raw_id),
                    "raw_scene_id": sc_raw_id,
                    "interval": make_interval(sc_s, sc_e),
                    "enter": sc.get("enter"),
                    "motion": {
                        "zoom": _safe_float(sc_mot.get("zoom")),
                        "rotate": _safe_float(sc_mot.get("rotate")),
                        "pan": sc_mot.get("pan"),
                        "drift": _safe_float(sc_mot.get("drift")),
                    },
                    "track_summary": _summarize_scene_track(sc.get("track")),
                }
            )

        shot_performances.append(
            {
                "shot_id": shot_id,
                "raw_shot_id": str(sh.get("id") or f"shot_{idx:03d}"),
                "index": idx,
                "interval": make_interval(start_s, end_s),
                "frame_range": [start_frame, end_frame],
                "production_label": prod_label,
                "production_label_zh": prod_label_zh,
                "confidence": round(confidence, 4) if confidence is not None else None,
                "verdict": sh.get("verdict"),
                "transition_in": transition_in,
                "camera_motion": camera_motion,
                "visual_craft": visual_craft,
                "motion_events": shot_motion_events,
                "linked_scenes": linked_scenes,
                "source": "tool_measured",
            }
        )

    transition_duration_stats: dict[str, Any] = {
        "count_non_zero": len(non_zero_tr_durations),
        "min_s": round(min(non_zero_tr_durations), 3) if non_zero_tr_durations else None,
        "median_s": round(float(statistics.median(non_zero_tr_durations)), 3)
        if non_zero_tr_durations
        else None,
        "mean_s": round(sum(non_zero_tr_durations) / len(non_zero_tr_durations), 3)
        if non_zero_tr_durations
        else None,
        "max_s": round(max(non_zero_tr_durations), 3) if non_zero_tr_durations else None,
    }

    # -------------------------------------------------------------------------
    # 2. Multi-Modal Audiovisual Association Graph (Strict Statistical Rigor)
    # -------------------------------------------------------------------------
    sfx_events = _extract_sfx_events(rea_breakdown, timeline_data)
    sfx_times = [float(e["t"]) for e in sfx_events]
    sfx_labels = [f"{e.get('group') or e.get('type') or 'sfx'}@{format_mmss(float(e['t']))}" for e in sfx_events]

    transition_times: list[float] = []
    transition_labels: list[str] = []
    cut_times: list[float] = []
    cut_labels: list[str] = []
    for sp in shot_performances:
        if int(sp["index"]) > 1:
            t_cut = float(sp["interval"]["start_s"])
            if t_cut > 0.0:
                cut_times.append(t_cut)
                cut_labels.append(str(sp["shot_id"]))
                tr_iv = sp["transition_in"]["interval"]
                t_tr = float(tr_iv["start_s"])
                transition_times.append(t_tr)
                transition_labels.append(f"{sp['shot_id']}:{sp['transition_in']['type']}")

    motion_times = [float(m["t0"]) for m in all_motion_events]
    motion_labels = [
        f"{m['event_id']}:{m.get('kind') or 'motion'}/{m.get('slide') or m.get('easing') or '-'}"
        for m in all_motion_events
    ]

    text_times = [float(_safe_float(e.get("t0"), 0.0) or 0.0) for e in resolved_text_events]
    text_labels = [_short_cue(str(e.get("text") or ""), 10) for e in resolved_text_events]

    stickers = _extract_stickers(rea_breakdown, timeline_data)
    sticker_times = [float(st["t0"]) for st in stickers]
    sticker_labels = [f"{st['id']}:{st['kind']}" for st in stickers]

    music = _as_dict(audio.get("music"))
    beats_raw = [float(b) for b in (music.get("beats") or []) if _safe_float(b) is not None]
    beats_raw.sort()
    beat_labels = [f"beat@{format_mmss(b)}" for b in beats_raw]

    visual_events = extract_visual_events(rea_breakdown)
    change_kfs = [k for k in visual_events["keyframes"] if k.get("role") != "first"]
    visual_change_pairs: list[tuple[float, str]] = [
        (float(k["t"]), f"kf@{k.get('shot_id') or format_mmss(float(k['t']))}") for k in change_kfs
    ]
    for ct, clbl in zip(cut_times, cut_labels):
        if all(abs(ct - vt) > 0.05 for vt, _ in visual_change_pairs):
            visual_change_pairs.append((ct, clbl))
    visual_change_pairs.sort(key=lambda item: item[0])
    visual_change_times = [item[0] for item in visual_change_pairs]
    visual_change_labels = [item[1] for item in visual_change_pairs]

    prosody_lines = list((prosody_data or {}).get("lines") or [])
    seg_source = speech_segments if speech_segments else prosody_lines
    sentence_times: list[float] = []
    sentence_labels: list[str] = []
    for seg in seg_source:
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        t0 = _safe_float(seg.get("start"), 0.0)
        if t0 is not None:
            sentence_times.append(round(max(0.0, t0), 3))
            sentence_labels.append(_short_cue(txt, 10))

    words, pauses = extract_word_timeline(speech_segments)
    if not pauses and prosody_lines:
        for row in prosody_lines:
            pb = _safe_float(row.get("pause_before_s"))
            st = _safe_float(row.get("start"))
            if pb is not None and pb >= 0.4 and st is not None:
                pauses.append(
                    {
                        "t": round(max(0.0, st - pb), 3),
                        "end": round(st, 3),
                        "dur": round(pb, 2),
                        "strong": pb >= 0.8,
                        "time_label": format_mmss(st),
                        "next_cue": _short_cue(str(row.get("text") or ""), 6),
                    }
                )
    word_times = [float(w["start"]) for w in words]
    word_labels = [str(w["word"]) for w in words]

    prosody_peak_times, prosody_peak_labels = _extract_prosody_peaks(prosody_lines)

    pair_specs: list[tuple[str, str, str, list[float], list[str], list[float], list[str], float]] = [
        ("sfx_to_transition", "sfx", "transitions", sfx_times, sfx_labels, transition_times, transition_labels, 0.25),
        ("sfx_to_motion_event", "sfx", "motion_events", sfx_times, sfx_labels, motion_times, motion_labels, 0.25),
        ("sfx_to_text_onset", "sfx", "text_onsets", sfx_times, sfx_labels, text_times, text_labels, 0.25),
        ("sfx_to_sticker", "sfx", "stickers", sfx_times, sfx_labels, sticker_times, sticker_labels, 0.30),
        ("music_beat_to_cut", "cuts", "music_beats", cut_times, cut_labels, beats_raw, beat_labels, 0.12),
        (
            "music_beat_to_motion_event",
            "motion_events",
            "music_beats",
            motion_times,
            motion_labels,
            beats_raw,
            beat_labels,
            0.12,
        ),
        (
            "visual_change_to_sentence_start",
            "visual_changes",
            "sentence_starts",
            visual_change_times,
            visual_change_labels,
            sentence_times,
            sentence_labels,
            0.30,
        ),
        (
            "visual_change_to_word_start",
            "visual_changes",
            "word_starts",
            visual_change_times,
            visual_change_labels,
            word_times,
            word_labels,
            0.15,
        ),
        (
            "prosody_peak_to_text_onset",
            "prosody_peaks",
            "text_onsets",
            prosody_peak_times,
            prosody_peak_labels,
            text_times,
            text_labels,
            0.35,
        ),
    ]

    pairs_out: dict[str, dict[str, Any]] = {}
    for p_idx, (pair_name, src_name, tgt_name, src_ts, src_lbls, tgt_ts, tgt_lbls, win_s) in enumerate(
        pair_specs
    ):
        res = compute_shift_permutation_association(
            src_ts,
            tgt_ts,
            duration_s=duration_s,
            window_s=win_s,
            n_perm=999,
            seed=seed + p_idx * 17,
            source_labels=src_lbls,
            target_labels=tgt_lbls,
        )
        res["pair"] = pair_name
        res["source_stream"] = src_name
        res["target_stream"] = tgt_name
        pairs_out[pair_name] = res

    tested_pairs_count = _apply_benjamini_hochberg(list(pairs_out.values()))
    elevated_pairs = [name for name, res in pairs_out.items() if res["statistically_elevated"]]

    # Per-SFX-motif reuse associations (groups with count >= 3)
    sfx_by_group: dict[str, list[dict[str, Any]]] = {}
    for ev in sfx_events:
        grp = ev.get("group")
        if grp:
            sfx_by_group.setdefault(str(grp), []).append(ev)

    motif_targets: list[tuple[str, list[float], list[str], float]] = [
        ("transition", transition_times, transition_labels, 0.25),
        ("motion_event", motion_times, motion_labels, 0.25),
        ("text_onset", text_times, text_labels, 0.25),
        ("sticker", sticker_times, sticker_labels, 0.30),
    ]
    sfx_motif_associations: list[dict[str, Any]] = []
    ranked_groups = sorted(
        ((g, evs) for g, evs in sfx_by_group.items() if len(evs) >= 3),
        key=lambda item: (-len(item[1]), item[0]),
    )[:10]
    for g_idx, (grp_name, grp_evs) in enumerate(ranked_groups):
        g_times = [float(e["t"]) for e in grp_evs]
        g_labels = [f"{grp_name}@{format_mmss(float(e['t']))}" for e in grp_evs]
        type_counts: dict[str, int] = {}
        for e in grp_evs:
            et = str(e.get("type") or "other")
            type_counts[et] = type_counts.get(et, 0) + 1
        dominant_type = max(type_counts.items(), key=lambda kv: kv[1])[0]

        g_assocs: dict[str, dict[str, Any]] = {}
        best_target: str | None = None
        best_excess = -1e9
        for t_idx, (t_key, tt, tl, win_s) in enumerate(motif_targets):
            assoc = compute_shift_permutation_association(
                g_times,
                tt,
                duration_s=duration_s,
                window_s=win_s,
                n_perm=999,
                seed=seed + 500 + g_idx * 31 + t_idx * 7,
                source_labels=g_labels,
                target_labels=tl,
            )
            g_assocs[t_key] = assoc
            if assoc["measured_hits"] > 0 and float(assoc["excess_pct"]) > best_excess:
                best_excess = float(assoc["excess_pct"])
                best_target = t_key
        _apply_benjamini_hochberg(list(g_assocs.values()))

        sfx_motif_associations.append(
            {
                "group": grp_name,
                "count": len(grp_evs),
                "dominant_type": dominant_type,
                "relation_type": "association",
                "source": "tool_measured",
                "sample_times": [round(t, 2) for t in g_times[:8]],
                "primary_visual_association": best_target,
                "associations": g_assocs,
            }
        )

    av_associations = {
        "relation_type": "association",
        "source": "tool_measured",
        "method": "circular_shift_permutation",
        "multiple_testing_correction": "benjamini_hochberg_fdr",
        "tested_pairs_count": tested_pairs_count,
        "note": (
            "所有音画关联均经全周期循环时移置换检验与 Benjamini-Hochberg FDR 多重检验校正"
            "（保留事件自然聚集性），仅报告统计关联度，不作因果推断。"
        ),
        "pairs": pairs_out,
        "elevated_pairs": elevated_pairs,
        "sfx_motif_associations": sfx_motif_associations,
    }

    # -------------------------------------------------------------------------
    # 3. 10-Track Synchronized Rhythm Data (`rhythm_tracks_v2`)
    # -------------------------------------------------------------------------
    step_s = 2.0 if duration_s > 120.0 else 0.5
    window_s = 10.0 if duration_s > 30.0 else max(3.0, round(duration_s / 4.0, 1))
    half_w = window_s / 2.0

    times: list[float] = []
    cur = 0.0
    while cur < duration_s - 1e-6:
        times.append(round(cur, 2))
        cur += step_s
    if not times or times[-1] < duration_s - 0.1:
        times.append(round(duration_s, 2))

    # Speech units for speech_rate_curve (words if available, else segment midpoint approximation)
    if words:
        speech_units: list[tuple[float, int]] = [
            (0.5 * (float(w["start"]) + float(w["end"])), len(_clean_chars(str(w["word"]))))
            for w in words
        ]
    else:
        speech_units = []
        for seg in seg_source:
            txt = _clean_chars(str(seg.get("text") or ""))
            if not txt:
                continue
            s0 = float(_safe_float(seg.get("start"), 0.0) or 0.0)
            s1 = max(s0, float(_safe_float(seg.get("end"), s0) or s0))
            speech_units.append((0.5 * (s0 + s1), len(txt)))

    # Precompute flow reference for motion_intensity_curve
    flow_values = [
        float(sp["camera_motion"]["cv_features"]["flow_median"])
        for sp in shot_performances
        if sp["camera_motion"]["cv_features"].get("flow_median") is not None
    ]
    has_any_flow = len(flow_values) > 0
    has_any_motion_events = len(all_motion_events) > 0
    p95_flow = float(np.percentile(flow_values, 95)) if flow_values else 1.0
    flow_scale = max(1.5, p95_flow)

    # Precompute prosody pitch spans
    voiced_spans: list[tuple[float, float, float]] = []
    for row in prosody_lines:
        f0 = _safe_float((row.get("prosody") or {}).get("f0_hz"))
        if f0 is not None and f0 > 0.0:
            r0 = float(_safe_float(row.get("start"), 0.0) or 0.0)
            r1 = max(r0 + 0.05, float(_safe_float(row.get("end"), r0) or r0))
            voiced_spans.append((r0, r1, f0))

    visual_change_curve: list[list[float]] = []
    motion_intensity_curve: list[list[float | None]] = []
    speech_rate_curve: list[list[float]] = []
    prosody_pitch_curve: list[list[float | None]] = []
    text_density_curve: list[list[float]] = []

    for t in times:
        a = max(0.0, t - half_w)
        b = min(duration_s, t + half_w)
        span_min = max(1e-3, (b - a) / 60.0)

        vc_cnt = sum(1 for vt in visual_change_times if a <= vt <= b)
        ch_cnt = sum(clen for wt, clen in speech_units if a <= wt <= b)
        tx_cnt = sum(1 for tt in text_times if a <= tt <= b)

        visual_change_curve.append([t, round(vc_cnt / span_min, 1)])
        speech_rate_curve.append([t, round(ch_cnt / span_min, 1)])
        text_density_curve.append([t, round(tx_cnt / span_min, 1)])

        # Motion intensity curve (0-100, null when features missing)
        if not has_any_flow and not has_any_motion_events:
            motion_intensity_curve.append([t, None])
        else:
            shot_flow: float | None = None
            for sp in shot_performances:
                s0 = float(sp["interval"]["start_s"])
                s1 = float(sp["interval"]["end_s"])
                if s0 <= t <= s1:
                    shot_flow = sp["camera_motion"]["cv_features"].get("flow_median")
                    break
            mot_cnt = sum(1 for mt in motion_times if a <= mt <= b)
            mot_rate = mot_cnt / span_min
            if has_any_flow:
                if shot_flow is None and not has_any_motion_events:
                    motion_intensity_curve.append([t, None])
                else:
                    flow_part = min(70.0, (float(shot_flow or 0.0) / flow_scale) * 70.0)
                    ev_part = min(30.0, mot_rate * 2.5)
                    motion_intensity_curve.append([t, round(min(100.0, flow_part + ev_part), 1)])
            else:
                motion_intensity_curve.append([t, round(min(100.0, mot_rate * 5.0), 1)])

        # Prosody pitch curve (Hz, null when unvoiced)
        bin_lo = max(0.0, t - 0.5 * step_s)
        bin_hi = min(duration_s, t + 0.5 * step_s)
        f0_hits = [f0 for r0, r1, f0 in voiced_spans if r0 <= bin_hi and r1 >= bin_lo]
        if f0_hits:
            prosody_pitch_curve.append([t, round(sum(f0_hits) / len(f0_hits), 1)])
        else:
            prosody_pitch_curve.append([t, None])

    audio_energy_curve = _build_audio_energy_curve(run_dir, rea_breakdown, times, duration_s)

    music_segments = [
        [round(float(seg[0]), 3), round(float(seg[1]), 3)]
        for seg in (music.get("segments") or [])
        if isinstance(seg, (list, tuple))
        and len(seg) >= 2
        and _safe_float(seg[0]) is not None
        and _safe_float(seg[1]) is not None
    ]
    music_section_changes = [
        round(float(x), 3) for x in (music.get("section_changes") or []) if _safe_float(x) is not None
    ]

    rhythm_tracks_v2 = {
        "duration": round(duration_s, 3),
        "step_s": step_s,
        "window_s": window_s,
        "cuts": [round(t, 3) for t in cut_times],
        "visual_change_curve": visual_change_curve,
        "motion_intensity_curve": motion_intensity_curve,
        "speech_rate_curve": speech_rate_curve,
        "prosody_pitch_curve": prosody_pitch_curve,
        "pauses": pauses,
        "audio_energy_curve": audio_energy_curve,
        "music_segments": music_segments,
        "music_section_changes": music_section_changes,
        "beats": [round(b, 3) for b in beats_raw],
        "sfx_events": sfx_events,
        "text_density_curve": text_density_curve,
    }

    ducking_analysis = measure_music_ducking(run_dir, rea_breakdown)

    raw_tempo_bpm = audio.get("tempo_bpm")
    if raw_tempo_bpm is None:
        raw_tempo_bpm = music.get("tempo_bpm")
    tempo_bpm_val = _safe_float(raw_tempo_bpm)
    tempo_bpm = round(tempo_bpm_val, 1) if tempo_bpm_val is not None and tempo_bpm_val > 0.0 else None

    return {
        "schema_version": SCHEMA_VERSION,
        "run_envelope": run_envelope,
        "media_id": media_id,
        "source": "tool_measured",
        "tempo_bpm": tempo_bpm,
        "shot_performances": shot_performances,
        "transition_counts": transition_counts,
        "transition_duration_stats": transition_duration_stats,
        "camera_move_counts": camera_move_counts,
        "easing_counts": easing_counts,
        "slide_counts": slide_counts,
        "total_motion_events": len(all_motion_events),
        "av_associations": av_associations,
        "rhythm_tracks_v2": rhythm_tracks_v2,
        "ducking_analysis": ducking_analysis,
        "track_registry": TRACK_REGISTRY_V2,
        "feature_registry": CV_FEATURE_REGISTRY_V2,
        "text_motion_summary": _summarize_text_motion_report(text_motion_report),
    }
