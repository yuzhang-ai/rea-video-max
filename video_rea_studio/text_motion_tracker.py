"""Fast FFmpeg RGB24 burst decoder and deterministic numpy text animation classifier.

Tracks enter/exit animation types, timing bounds, foreground/background colors, and WCAG contrast
for prioritized on-screen text events without requiring OpenCV, SciPy, or scikit-learn.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from video_rea_studio.v2_schema import SCHEMA_VERSION, make_interval, scoped_id

ANIM_TYPES: frozenset[str] = frozenset({
    "instant",
    "fade",
    "pop_scale",
    "slide_left",
    "slide_right",
    "slide_up",
    "slide_down",
    "wipe_reveal",
    "unknown",
})

_PRIORITY_ROLE_TOKENS: tuple[str, ...] = ("标题", "花字", "title", "huazi", "headline")
_SLIDE_FLIP: dict[str, str] = {
    "slide_up": "slide_down",
    "slide_down": "slide_up",
    "slide_left": "slide_right",
    "slide_right": "slide_left",
}
_DIM_RE = re.compile(r",\s*(\d{2,5})x(\d{2,5})(?:[\s,]|$)")


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else default
    if isinstance(val, str):
        try:
            f = float(val.strip())
            return f if math.isfinite(f) else default
        except ValueError:
            return default
    return default


def _extract_event_times(ev: dict[str, Any]) -> tuple[float, float]:
    interval = ev.get("interval")
    if isinstance(interval, dict) and interval.get("start_s") is not None:
        t0 = _safe_float(interval.get("start_s"), 0.0)
        t1 = _safe_float(interval.get("end_s"), t0)
        return max(0.0, t0), max(max(0.0, t0), t1)
    raw_t0 = ev.get("t0") if ev.get("t0") is not None else ev.get("start")
    raw_t1 = ev.get("t1") if ev.get("t1") is not None else ev.get("end")
    t0 = max(0.0, _safe_float(raw_t0, 0.0))
    t1 = max(t0, _safe_float(raw_t1, t0))
    return t0, t1


def _extract_event_role(ev: dict[str, Any]) -> str:
    for key in ("role", "kind_zh", "kind"):
        val = ev.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "text"


def _is_priority_role(role: str) -> bool:
    low = role.strip().lower()
    return any(tok in low for tok in _PRIORITY_ROLE_TOKENS)


def normalize_bbox(
    raw_bbox: Any,
    frame_w: int = 0,
    frame_h: int = 0,
    *,
    bbox_format: str | None = None,
) -> tuple[float, float, float, float] | None:
    """Normalize explicit or inferred bbox formats into clamped normalized `(x, y, w, h)`."""
    if raw_bbox is None:
        return None

    fmt = str(bbox_format or "").strip().lower()
    inferred_dict_fmt: str | None = None
    vals: list[float] | None = None

    if isinstance(raw_bbox, dict):
        if all(k in raw_bbox for k in ("x1", "y1", "x2", "y2")):
            inferred_dict_fmt = "xyxy"
            vals = [
                _safe_float(raw_bbox["x1"], -1.0),
                _safe_float(raw_bbox["y1"], -1.0),
                _safe_float(raw_bbox["x2"], -1.0),
                _safe_float(raw_bbox["y2"], -1.0),
            ]
        elif all(k in raw_bbox for k in ("cx", "cy", "w", "h")):
            inferred_dict_fmt = "cxcywh"
            vals = [
                _safe_float(raw_bbox["cx"], -1.0),
                _safe_float(raw_bbox["cy"], -1.0),
                _safe_float(raw_bbox["w"], -1.0),
                _safe_float(raw_bbox["h"], -1.0),
            ]
        elif all(k in raw_bbox for k in ("x", "y", "w", "h")):
            inferred_dict_fmt = "xywh"
            vals = [
                _safe_float(raw_bbox["x"], -1.0),
                _safe_float(raw_bbox["y"], -1.0),
                _safe_float(raw_bbox["w"], -1.0),
                _safe_float(raw_bbox["h"], -1.0),
            ]
    elif isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        parsed: list[float] = []
        for v in raw_bbox:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                parsed.append(float(v))
            else:
                return None
        vals = parsed

    if vals is None or len(vals) != 4:
        return None

    a, b, c, d = vals
    eff_fmt = fmt or (inferred_dict_fmt or "")
    is_pixel_vals = max(abs(a), abs(b), abs(c), abs(d)) > 1.05

    # Respect explicit bbox_format before falling back to heuristic inference.
    if eff_fmt in ("px_xywh", "px_xyxy", "px_x1y1x2y2", "px_cxcywh"):
        if frame_w <= 0 or frame_h <= 0:
            return None
        fw = float(frame_w)
        fh = float(frame_h)
        if eff_fmt in ("px_xyxy", "px_x1y1x2y2"):
            if c <= a or d <= b:
                return None
            x, y, w, h = a / fw, b / fh, (c - a) / fw, (d - b) / fh
        elif eff_fmt == "px_cxcywh":
            w, h = c / fw, d / fh
            x, y = (a / fw) - 0.5 * w, (b / fh) - 0.5 * h
        else:
            x, y, w, h = a / fw, b / fh, c / fw, d / fh
    elif eff_fmt in ("xywh", "xyxy", "x1y1x2y2", "cxcywh"):
        if is_pixel_vals:
            if frame_w <= 0 or frame_h <= 0:
                return None
            fw = float(frame_w)
            fh = float(frame_h)
            na, nb, nc, nd = a / fw, b / fh, c / fw, d / fh
        else:
            na, nb, nc, nd = a, b, c, d

        if eff_fmt in ("xyxy", "x1y1x2y2"):
            if nc <= na or nd <= nb:
                return None
            x, y, w, h = na, nb, nc - na, nd - nb
        elif eff_fmt == "cxcywh":
            w, h = nc, nd
            x, y = na - 0.5 * w, nb - 0.5 * h
        else:
            x, y, w, h = na, nb, nc, nd
    else:
        # Heuristic fallback only when bbox_format is not explicitly specified.
        if is_pixel_vals:
            if frame_w <= 0 or frame_h <= 0:
                return None
            fw = float(frame_w)
            fh = float(frame_h)
            if (a + c > fw * 1.02 or b + d > fh * 1.02) and c > a and d > b:
                x, y, w, h = a / fw, b / fh, (c - a) / fw, (d - b) / fh
            else:
                x, y, w, h = a / fw, b / fh, c / fw, d / fh
        else:
            if (a + c > 1.02 or b + d > 1.02) and c > a and d > b:
                x, y, w, h = a, b, c - a, d - b
            else:
                x, y, w, h = a, b, c, d

    x0 = max(0.0, min(1.0, x))
    y0 = max(0.0, min(1.0, y))
    x1 = max(x0, min(1.0, x + w))
    y1 = max(y0, min(1.0, y + h))
    w_clamped = x1 - x0
    h_clamped = y1 - y0
    if w_clamped < 0.005 or h_clamped < 0.005:
        return None
    return (round(x0, 4), round(y0, 4), round(w_clamped, 4), round(h_clamped, 4))


def select_priority_events(
    text_events: list[dict[str, Any]],
    *,
    duration_s: float,
    max_tracks: int = 80,
) -> list[dict[str, Any]]:
    """Select up to `max_tracks` highest-value deduplicated text events across priority tiers."""
    if not text_events or max_tracks <= 0:
        return []

    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, float, float]] = set()
    for ev in text_events:
        if not isinstance(ev, dict):
            continue
        txt = str(ev.get("text") or "").strip()
        if not txt:
            continue
        t0, t1 = _extract_event_times(ev)
        key = (" ".join(txt.lower().split()), round(t0, 2), round(t1, 2))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        item = dict(ev)
        item["_t0"] = t0
        item["_t1"] = t1
        item["_dur"] = max(0.0, t1 - t0)
        item["_role"] = _extract_event_role(ev)
        deduped.append(item)

    if len(deduped) <= max_tracks:
        deduped.sort(key=lambda e: (e["_t0"], e["_t1"]))
        return deduped

    selected_indices: set[int] = set()
    end_zone_start = max(0.0, duration_s - 15.0)

    # Tier 1: priority roles (title / huazi)
    tier1 = [i for i, e in enumerate(deduped) if _is_priority_role(e["_role"])]
    tier1.sort(key=lambda i: (-deduped[i]["_dur"], deduped[i]["_t0"]))
    for i in tier1:
        if len(selected_indices) >= max_tracks:
            break
        selected_indices.add(i)

    # Tier 2: opening 15s and ending 15s
    if len(selected_indices) < max_tracks:
        tier2 = [
            i
            for i, e in enumerate(deduped)
            if i not in selected_indices and (e["_t0"] <= 15.0 or e["_t1"] >= end_zone_start)
        ]
        tier2.sort(key=lambda i: (-deduped[i]["_dur"], deduped[i]["_t0"]))
        for i in tier2:
            if len(selected_indices) >= max_tracks:
                break
            selected_indices.add(i)

    # Tier 3: longest-duration events (up to half of remaining budget)
    remaining_budget = max_tracks - len(selected_indices)
    if remaining_budget > 0:
        leftover = [i for i in range(len(deduped)) if i not in selected_indices]
        long_quota = max(1, remaining_budget // 2) if len(leftover) > remaining_budget else len(leftover)
        by_dur = sorted(leftover, key=lambda i: (-deduped[i]["_dur"], deduped[i]["_t0"]))
        for i in by_dur[:long_quota]:
            selected_indices.add(i)

    # Tier 4: evenly spaced remainder across chronological timeline
    remaining_budget = max_tracks - len(selected_indices)
    if remaining_budget > 0:
        leftover = sorted(
            [i for i in range(len(deduped)) if i not in selected_indices],
            key=lambda i: (deduped[i]["_t0"], deduped[i]["_t1"]),
        )
        if len(leftover) <= remaining_budget:
            selected_indices.update(leftover)
        else:
            step = (len(leftover) - 1) / max(1, remaining_budget - 1) if remaining_budget > 1 else 0.0
            for k in range(remaining_budget):
                pos = min(len(leftover) - 1, round(k * step))
                selected_indices.add(leftover[pos])

    chosen = [deduped[i] for i in selected_indices]
    chosen.sort(key=lambda e: (e["_t0"], e["_t1"]))
    return chosen


def merge_burst_windows(
    windows: list[tuple[float, float]],
    *,
    merge_gap_s: float = 0.6,
    max_span_s: float = 8.0,
) -> list[tuple[float, float]]:
    """Merge overlapping or nearby burst time windows into bounded FFmpeg decode spans."""
    cleaned = sorted(
        [(max(0.0, float(a)), max(0.0, float(b))) for a, b in windows if float(b) > float(a) + 1e-4],
        key=lambda ab: (ab[0], ab[1]),
    )
    if not cleaned:
        return []

    merged: list[tuple[float, float]] = [cleaned[0]]
    for start_s, end_s in cleaned[1:]:
        cur_start, cur_end = merged[-1]
        cand_end = max(cur_end, end_s)
        if start_s <= cur_end + merge_gap_s and (cand_end - cur_start) <= max_span_s:
            merged[-1] = (cur_start, cand_end)
        else:
            merged.append((start_s, end_s))
    return [(round(a, 4), round(b, 4)) for a, b in merged]


def _resolve_ffmpeg_bin(ffmpeg: str) -> str | None:
    if not ffmpeg:
        return None
    p = Path(ffmpeg)
    if p.is_file():
        return str(p)
    return shutil.which(ffmpeg)


def _probe_video_dimensions(video_path: Path, ffmpeg_bin: str) -> tuple[int, int] | None:
    ff_path = Path(ffmpeg_bin)
    ffprobe_candidates = [
        str(ff_path.with_name("ffprobe.exe" if ff_path.suffix.lower() == ".exe" else "ffprobe")),
        shutil.which("ffprobe") or "",
    ]
    for probe in ffprobe_candidates:
        if not probe:
            continue
        if not Path(probe).is_file() and shutil.which(probe) is None:
            continue
        try:
            proc = subprocess.run(
                [
                    probe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "json",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                streams = data.get("streams") or []
                if streams and isinstance(streams[0], dict):
                    w = int(streams[0].get("width") or 0)
                    h = int(streams[0].get("height") or 0)
                    if w > 0 and h > 0:
                        return w, h
        except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
            continue

    # Fallback: parse ffmpeg banner stderr
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-i", str(video_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        for line in proc.stderr.splitlines():
            if "Video:" in line:
                m = _DIM_RE.search(line)
                if m:
                    return int(m.group(1)), int(m.group(2))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _compute_decode_size(src_w: int, src_h: int, max_edge: int = 480) -> tuple[int, int]:
    if src_w <= 0 or src_h <= 0:
        return 480, 270
    scale = min(1.0, max_edge / float(max(src_w, src_h)))
    dw = max(16, round(src_w * scale) // 2 * 2)
    dh = max(16, round(src_h * scale) // 2 * 2)
    return dw, dh


def _decode_span_rgb24(
    video_path: Path,
    ffmpeg_bin: str,
    *,
    span_start: float,
    span_end: float,
    burst_fps: float,
    decode_w: int,
    decode_h: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    span_dur = max(0.05, span_end - span_start)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-ss",
        f"{span_start:.4f}",
        "-i",
        str(video_path),
        "-t",
        f"{span_dur:.4f}",
        "-vf",
        f"fps={burst_fps:.4f},scale={decode_w}:{decode_h}:flags=fast_bilinear",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-an",
        "-sn",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=max(15.0, span_dur * 5.0 + 10.0),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    frame_bytes = decode_w * decode_h * 3
    if frame_bytes <= 0 or len(proc.stdout) < frame_bytes:
        return None
    n_frames = len(proc.stdout) // frame_bytes
    usable = memoryview(proc.stdout)[: n_frames * frame_bytes]
    frames = np.frombuffer(usable, dtype=np.uint8).reshape((n_frames, decode_h, decode_w, 3)).copy()
    timestamps = span_start + (np.arange(n_frames, dtype=np.float64) / max(1e-3, burst_fps))
    return frames, timestamps


def _rgb_to_hex(rgb: np.ndarray) -> str:
    flat = np.asarray(rgb, dtype=np.float64).reshape(-1)
    r = round(float(np.clip(flat[0], 0.0, 255.0)))
    g = round(float(np.clip(flat[1], 0.0, 255.0)))
    b = round(float(np.clip(flat[2], 0.0, 255.0)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _wcag_relative_luminance(rgb: np.ndarray) -> float:
    vals = np.clip(rgb.astype(np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(vals <= 0.03928, vals / 12.92, ((vals + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def _wcag_contrast_ratio(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    l1 = _wcag_relative_luminance(rgb1)
    l2 = _wcag_relative_luminance(rgb2)
    hi = max(l1, l2)
    lo = min(l1, l2)
    return round((hi + 0.05) / (lo + 0.05), 2)


def _compute_roi_coords(
    frame_h: int,
    frame_w: int,
    bbox_norm: tuple[float, float, float, float],
) -> tuple[int, int, int, int, int, int, int, int]:
    x, y, w, h = bbox_norm
    ix0 = max(0, min(frame_w - 2, round(x * frame_w)))
    iy0 = max(0, min(frame_h - 2, round(y * frame_h)))
    ix1 = max(ix0 + 2, min(frame_w, round((x + w) * frame_w)))
    iy1 = max(iy0 + 2, min(frame_h, round((y + h) * frame_h)))

    bw = max(4, ix1 - ix0)
    bh = max(4, iy1 - iy0)
    pad_x = max(6, round(bw * 0.45))
    pad_y = max(6, round(bh * 0.65))
    rx0 = max(0, ix0 - pad_x)
    ry0 = max(0, iy0 - pad_y)
    rx1 = min(frame_w, ix1 + pad_x)
    ry1 = min(frame_h, iy1 + pad_y)
    return ix0, iy0, ix1, iy1, rx0, ry0, rx1, ry1


def extract_color_and_contrast(
    frames_rgb: np.ndarray,
    bbox_norm: tuple[float, float, float, float],
    *,
    present_frame_idx: int = -1,
    bg_frame_idx: int | None = 0,
) -> tuple[str, str, float]:
    """Estimate foreground hex, background hex, and WCAG 2.1 contrast ratio inside `bbox_norm`."""
    if frames_rgb.ndim != 4 or frames_rgb.shape[0] == 0:
        return "#ffffff", "#000000", 1.0

    t_len, fh, fw, _ = frames_rgb.shape
    ix0, iy0, ix1, iy1, rx0, ry0, rx1, ry1 = _compute_roi_coords(fh, fw, bbox_norm)
    p_idx = present_frame_idx if present_frame_idx >= 0 else t_len + present_frame_idx
    p_idx = max(0, min(t_len - 1, p_idx))

    present_roi = frames_rgb[p_idx, ry0:ry1, rx0:rx1, :].astype(np.float32)
    lx0, ly0, lx1, ly1 = ix0 - rx0, iy0 - ry0, ix1 - rx0, iy1 - ry0
    inner_present = present_roi[ly0:ly1, lx0:lx1, :]

    # Build border-ring background estimate.
    border_mask = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
    border_mask[ly0:ly1, lx0:lx1] = False
    border_pixels = present_roi[border_mask]
    border_rgb = (
        np.median(border_pixels, axis=0)
        if border_pixels.size > 0
        else np.median(inner_present.reshape(-1, 3), axis=0)
    )

    bg_rgb = border_rgb
    fg_rgb = np.median(inner_present.reshape(-1, 3), axis=0)

    if bg_frame_idx is not None and 0 <= bg_frame_idx < t_len and bg_frame_idx != p_idx:
        bg_inner = frames_rgb[bg_frame_idx, iy0:iy1, ix0:ix1, :].astype(np.float32)
        diff = np.max(np.abs(inner_present - bg_inner), axis=-1)
        peak = float(np.percentile(diff, 95)) if diff.size > 0 else 0.0
        if peak >= 12.0:
            fg_mask = diff >= max(12.0, 0.40 * peak)
            if int(np.sum(fg_mask)) >= 3:
                fg_rgb = np.median(inner_present[fg_mask], axis=0)
                bg_rgb = np.median(bg_inner.reshape(-1, 3), axis=0)
                return _rgb_to_hex(fg_rgb), _rgb_to_hex(bg_rgb), _wcag_contrast_ratio(fg_rgb, bg_rgb)

    # Fallback: contrast pixels inside inner box farthest from border median RGB
    dist_from_bg = np.linalg.norm(inner_present - border_rgb[None, None, :], axis=-1)
    if dist_from_bg.size > 0:
        thr = float(np.percentile(dist_from_bg, 85))
        fg_pixels = inner_present[dist_from_bg >= max(10.0, thr)]
        if fg_pixels.size > 0:
            fg_rgb = np.median(fg_pixels, axis=0)
    return _rgb_to_hex(fg_rgb), _rgb_to_hex(bg_rgb), _wcag_contrast_ratio(fg_rgb, bg_rgb)


def _mean_edge_energy(gray_patch: np.ndarray) -> float:
    if gray_patch.shape[0] < 2 or gray_patch.shape[1] < 2:
        return 0.0
    dx = np.abs(np.diff(gray_patch, axis=1))
    dy = np.abs(np.diff(gray_patch, axis=0))
    return float(dx.mean() + dy.mean())


def classify_burst_animation(
    frames_rgb: np.ndarray,
    timestamps: np.ndarray,
    *,
    bbox_norm: tuple[float, float, float, float],
    phase: str = "in",
    target_t: float | None = None,
    window_s: float | None = None,
) -> dict[str, Any]:
    """Deterministically classify a text enter/exit burst into canonical animation types via numpy."""
    if frames_rgb.ndim != 4 or frames_rgb.shape[0] < 2 or len(timestamps) != frames_rgb.shape[0]:
        fallback_t = round(float(target_t or 0.0), 3)
        return {
            "anim": "unknown",
            "bounds": [fallback_t, fallback_t],
            "duration_ms": 0,
            "confidence": 0.0,
            "present_frame_idx": 0,
            "bg_frame_idx": 0,
        }

    is_out = phase.strip().lower() == "out"
    seq = frames_rgb[::-1] if is_out else frames_rgb
    t_len, fh, fw, _ = seq.shape

    ix0, iy0, ix1, iy1, rx0, ry0, rx1, ry1 = _compute_roi_coords(fh, fw, bbox_norm)
    lx0, ly0, lx1, ly1 = ix0 - rx0, iy0 - ry0, ix1 - rx0, iy1 - ry0

    roi = seq[:, ry0:ry1, rx0:rx1, :].astype(np.float32)
    rh, rw = roi.shape[1], roi.shape[2]

    def _map_bounds(seq_lo: int, seq_hi: int) -> tuple[list[float], int]:
        seq_lo = max(0, min(t_len - 1, seq_lo))
        seq_hi = max(seq_lo, min(t_len - 1, seq_hi))
        if is_out:
            fwd_lo = (t_len - 1) - seq_hi
            fwd_hi = (t_len - 1) - seq_lo
        else:
            fwd_lo = seq_lo
            fwd_hi = seq_hi
        t_lo = round(float(timestamps[fwd_lo]), 3)
        t_hi = round(float(timestamps[fwd_hi]), 3)
        return [t_lo, t_hi], max(0, round((t_hi - t_lo) * 1000.0))

    present_fwd_idx = 0 if is_out else (t_len - 1)
    bg_fwd_idx = (t_len - 1) if is_out else 0

    def _unknown_result(seq_lo: int = 0, seq_hi: int = 0) -> dict[str, Any]:
        bnds, dur_ms = _map_bounds(seq_lo, seq_hi)
        return {
            "anim": "unknown",
            "bounds": bnds,
            "duration_ms": dur_ms,
            "confidence": 0.0,
            "present_frame_idx": present_fwd_idx,
            "bg_frame_idx": bg_fwd_idx,
        }

    # Pick clean absent (bg_ref) and steady-present (present_ref) reference frames.
    total_end_diff = float(np.percentile(np.max(np.abs(roi[-1] - roi[0]), axis=-1), 95))
    early_diff = float(np.percentile(np.max(np.abs(roi[1] - roi[0]), axis=-1), 95)) if t_len >= 3 else 0.0
    late_diff = float(np.percentile(np.max(np.abs(roi[-1] - roi[-2]), axis=-1), 95)) if t_len >= 3 else 0.0

    bg_ref = np.median(roi[:2], axis=0) if (t_len >= 5 and early_diff < 0.20 * max(1.0, total_end_diff)) else roi[0]
    present_ref = (
        np.median(roi[-2:], axis=0)
        if (t_len >= 5 and late_diff < 0.20 * max(1.0, total_end_diff))
        else roi[-1]
    )

    # Measure BOTH interior spatial edge/gradient energy (|dx| + |dy|) AND surround-ring background delta
    # so uniform full-frame brightness steps or unrelated border flashes are rejected as unknown.
    gray_seq = 0.299 * roi[:, :, :, 0] + 0.587 * roi[:, :, :, 1] + 0.114 * roi[:, :, :, 2]
    gray_present = 0.299 * present_ref[:, :, 0] + 0.587 * present_ref[:, :, 1] + 0.114 * present_ref[:, :, 2]
    gray_bg = 0.299 * bg_ref[:, :, 0] + 0.587 * bg_ref[:, :, 1] + 0.114 * bg_ref[:, :, 2]
    diff_gray = gray_present - gray_bg

    inner_gray_present = gray_present[ly0:ly1, lx0:lx1]
    inner_gray_bg = gray_bg[ly0:ly1, lx0:lx1]
    inner_diff_gray = diff_gray[ly0:ly1, lx0:lx1]

    inner_edge_present = _mean_edge_energy(inner_gray_present)
    inner_diff_edge = _mean_edge_energy(inner_diff_gray)
    inner_diff_edge_series = np.array(
        [_mean_edge_energy(gray_seq[t, ly0:ly1, lx0:lx1] - inner_gray_bg) for t in range(t_len)],
        dtype=np.float64,
    )
    peak_inner_diff_edge = float(np.max(inner_diff_edge_series)) if t_len > 0 else 0.0

    border_mask = np.ones((rh, rw), dtype=bool)
    border_mask[ly0:ly1, lx0:lx1] = False
    has_border = bool(np.any(border_mask))

    if has_border:
        border_diff_luma = diff_gray[border_mask]
        border_luma_delta = float(np.mean(np.abs(border_diff_luma)))
        border_luma_signed = float(np.median(border_diff_luma))
        border_rgb_shift = np.median((present_ref - bg_ref)[border_mask], axis=0).astype(np.float32)

        gx_diff = np.abs(np.diff(diff_gray, axis=1, prepend=diff_gray[:, :1]))
        gy_diff = np.abs(np.diff(diff_gray, axis=0, prepend=diff_gray[:1, :]))
        grad_diff_map = gx_diff + gy_diff
        border_diff_edge = float(np.mean(grad_diff_map[border_mask]))
    else:
        border_luma_delta = 0.0
        border_luma_signed = 0.0
        border_rgb_shift = np.zeros(3, dtype=np.float32)
        border_diff_edge = 0.0

    inner_luma_signed = float(np.mean(inner_diff_gray)) if inner_diff_gray.size > 0 else 0.0

    raw_rgb_diff_inner = present_ref[ly0:ly1, lx0:lx1] - bg_ref[ly0:ly1, lx0:lx1]
    inner_present_diff = np.max(np.abs(raw_rgb_diff_inner), axis=-1)
    peak_diff = float(np.percentile(inner_present_diff, 95)) if inner_present_diff.size > 0 else 0.0

    comp_inner_present_diff = np.max(np.abs(raw_rgb_diff_inner - border_rgb_shift[None, None, :]), axis=-1)
    comp_peak_diff = (
        float(np.percentile(comp_inner_present_diff, 95)) if comp_inner_present_diff.size > 0 else 0.0
    )

    # Guard 1: Weak raw or background-compensated foreground difference.
    if peak_diff < 10.0 or comp_peak_diff < 10.0:
        return _unknown_result(0, 0)

    # Guard 2: Flat / near-zero interior spatial gradient energy (blocks uniform brightness jumps).
    if inner_diff_edge < 2.0 or inner_edge_present < 1.5 or peak_inner_diff_edge < 2.0:
        return _unknown_result(0, 0)

    # Guard 3: Surround-ring background shift matches or overwhelms interior text edge step.
    if has_border and border_luma_delta >= 8.0:
        luma_step_diff = abs(inner_luma_signed - border_luma_signed)
        edge_distinct = inner_diff_edge >= max(2.5, border_diff_edge * 1.25)
        if not edge_distinct or (comp_peak_diff < 15.0 and luma_step_diff < 8.0):
            return _unknown_result(0, 0)

    # Compensate per-frame uniform background shifts when border ring shifts globally (>= 4.0).
    if has_border:
        border_shifts = np.median((roi - bg_ref[None, :, :, :])[:, border_mask, :], axis=1)
        shift_mag = np.max(np.abs(border_shifts), axis=-1)
        eff_shifts = np.where(shift_mag[:, None] >= 4.0, border_shifts, 0.0).astype(np.float32)
        d_map = np.max(np.abs((roi - bg_ref[None, :, :, :]) - eff_shifts[:, None, None, :]), axis=-1)
    else:
        d_map = np.max(np.abs(roi - bg_ref[None, :, :, :]), axis=-1)

    use_comp = has_border and float(np.max(np.abs(border_rgb_shift))) >= 4.0
    eff_inner_present_diff = comp_inner_present_diff if use_comp else inner_present_diff
    eff_peak_diff = comp_peak_diff if use_comp else peak_diff

    steady_thr = max(12.0, 0.35 * eff_peak_diff)
    steady_inner_mask = eff_inner_present_diff >= steady_thr
    if int(np.sum(steady_inner_mask)) < 4:
        steady_thr = max(8.0, 0.20 * eff_peak_diff)
        steady_inner_mask = eff_inner_present_diff >= steady_thr
    steady_area = int(np.sum(steady_inner_mask))
    if steady_area < 3:
        return _unknown_result(0, 0)

    sy_idx, sx_idx = np.nonzero(steady_inner_mask)
    steady_cx = float(lx0 + float(np.mean(sx_idx)))
    steady_cy = float(ly0 + float(np.mean(sy_idx)))
    steady_bw = max(2.0, float(np.max(sx_idx) - np.min(sx_idx) + 1))
    steady_bh = max(2.0, float(np.max(sy_idx) - np.min(sy_idx) + 1))
    steady_mean_diff = max(1.0, float(np.mean(eff_inner_present_diff[steady_inner_mask])))
    steady_total_excess = max(1.0, float(np.sum(np.maximum(0.0, eff_inner_present_diff - 6.0))))

    roi_thr = max(10.0, 0.22 * eff_peak_diff)
    steady_intensity = np.zeros(t_len, dtype=np.float64)
    roi_energy = np.zeros(t_len, dtype=np.float64)
    fg_area = np.zeros(t_len, dtype=np.int64)
    cx_arr = np.full(t_len, np.nan, dtype=np.float64)
    cy_arr = np.full(t_len, np.nan, dtype=np.float64)
    x0_arr = np.full(t_len, np.nan, dtype=np.float64)
    x1_arr = np.full(t_len, np.nan, dtype=np.float64)
    y0_arr = np.full(t_len, np.nan, dtype=np.float64)
    y1_arr = np.full(t_len, np.nan, dtype=np.float64)
    core_contrast = np.zeros(t_len, dtype=np.float64)

    min_active_px = max(4, round(0.06 * steady_area))

    for t in range(t_len):
        inner_d = d_map[t, ly0:ly1, lx0:lx1]
        steady_intensity[t] = float(np.mean(inner_d[steady_inner_mask])) / steady_mean_diff
        roi_energy[t] = min(1.5, float(np.sum(np.maximum(0.0, d_map[t] - 6.0))) / steady_total_excess)

        fmask = d_map[t] >= roi_thr
        area = int(np.sum(fmask))
        fg_area[t] = area
        if area >= min_active_px:
            ys, xs = np.nonzero(fmask)
            weights = d_map[t][fmask].astype(np.float64)
            w_sum = float(np.sum(weights))
            if w_sum > 1e-6:
                cx_arr[t] = float(np.dot(xs, weights) / w_sum)
                cy_arr[t] = float(np.dot(ys, weights) / w_sum)
            else:
                cx_arr[t] = float(np.mean(xs))
                cy_arr[t] = float(np.mean(ys))
            x0_arr[t] = float(np.percentile(xs, 2))
            x1_arr[t] = float(np.percentile(xs, 98))
            y0_arr[t] = float(np.percentile(ys, 2))
            y1_arr[t] = float(np.percentile(ys, 98))
            core_contrast[t] = float(np.percentile(weights, 85)) / max(1.0, eff_peak_diff)

    # Anchor onset on interior edge + intensity signal, then walk backwards only across contiguous
    # ROI slide-in approach frames so unrelated earlier border flashes are ignored.
    inner_edge_norm = inner_diff_edge_series / max(1e-6, inner_diff_edge)
    inner_onset_candidates = [
        t for t in range(1, t_len) if steady_intensity[t] >= 0.12 and inner_edge_norm[t] >= 0.10
    ]
    if not inner_onset_candidates:
        return _unknown_result(0, t_len - 1)

    onset_idx = inner_onset_candidates[0]
    while onset_idx > 1 and roi_energy[onset_idx - 1] >= 0.14 and fg_area[onset_idx - 1] >= min_active_px:
        onset_idx -= 1
    prev_absent = max(0, onset_idx - 1)

    settle_idx = t_len - 1
    for t in range(onset_idx, t_len):
        if steady_intensity[t] >= 0.85 and inner_edge_norm[t] >= 0.50:
            if not math.isnan(cx_arr[t]):
                cx_close = abs(cx_arr[t] - steady_cx) <= max(3.5, 0.18 * steady_bw)
                cy_close = abs(cy_arr[t] - steady_cy) <= max(3.5, 0.22 * steady_bh)
                if cx_close and cy_close:
                    settle_idx = t
                    break
            else:
                settle_idx = t
                break

    bnds, dur_ms = _map_bounds(prev_absent, settle_idx)
    contrast_strength = min(1.0, eff_peak_diff / 80.0)

    anim = "unknown"
    conf = 0.0

    # 1. Instant cut-in / cut-out (single frame step from absent to settled)
    if (settle_idx - prev_absent) <= 1:
        anim = "instant"
        conf = 0.65 + 0.30 * contrast_strength
    else:
        active_ts = [t for t in range(onset_idx, settle_idx + 1) if not math.isnan(cx_arr[t])]
        if len(active_ts) < 2:
            if 0.08 <= steady_intensity[onset_idx] <= 0.78 and steady_intensity[settle_idx] >= 0.85:
                anim = "fade"
                conf = 0.55 + 0.20 * contrast_strength
            else:
                anim = "instant"
                conf = 0.55 + 0.15 * contrast_strength
        else:
            t_first = active_ts[0]
            t_last = active_ts[-1]

            dx = float(cx_arr[t_last] - cx_arr[t_first])
            dy = float(cy_arr[t_last] - cy_arr[t_first])
            norm_dx = dx / steady_bw
            norm_dy = dy / steady_bh

            dx0 = float(x0_arr[t_last] - x0_arr[t_first])
            dx1 = float(x1_arr[t_last] - x1_arr[t_first])
            dy0 = float(y0_arr[t_last] - y0_arr[t_first])
            dy1 = float(y1_arr[t_last] - y1_arr[t_first])

            bw_first = max(1.0, float(x1_arr[t_first] - x0_arr[t_first] + 1.0))
            bw_last = max(1.0, float(x1_arr[t_last] - x0_arr[t_last] + 1.0))
            bh_first = max(1.0, float(y1_arr[t_first] - y0_arr[t_first] + 1.0))
            bh_last = max(1.0, float(y1_arr[t_last] - y0_arr[t_last] + 1.0))

            w_growth = (bw_last - bw_first) / steady_bw
            h_growth = (bh_last - bh_first) / steady_bh
            area_first = fg_area[t_first] / max(1.0, float(steady_area))
            area_last = fg_area[t_last] / max(1.0, float(steady_area))
            area_growth = area_last - area_first

            c_first = float(core_contrast[t_first])
            c_last = float(core_contrast[t_last])
            c_ramp = c_last - c_first
            int_ramp = float(steady_intensity[t_last] - steady_intensity[onset_idx])

            # 2. Slide detection (vertical or horizontal centroid translation)
            vert_slide_mag = abs(dy) >= max(3.5, 0.22 * steady_bh)
            horiz_slide_mag = abs(dx) >= max(4.0, 0.18 * steady_bw)

            if vert_slide_mag and abs(dy) >= abs(dx) * 1.15:
                clipped_margin = (dy < 0 and y1_arr[t_first] >= rh - 2.5) or (dy > 0 and y0_arr[t_first] <= 1.5)
                both_edges_same = (dy0 * dy > 0 and dy1 * dy > 0) and (
                    min(abs(dy0), abs(dy1)) >= 0.25 * max(abs(dy0), abs(dy1), 1e-6)
                )
                if clipped_margin or both_edges_same:
                    anim = "slide_up" if dy < 0 else "slide_down"
                    conf = min(0.95, 0.65 + 0.25 * min(1.0, abs(norm_dy)))

            if anim == "unknown" and horiz_slide_mag and abs(dx) >= abs(dy) * 1.15:
                clipped_margin = (dx < 0 and x1_arr[t_first] >= rw - 2.5) or (dx > 0 and x0_arr[t_first] <= 1.5)
                both_edges_same = (dx0 * dx > 0 and dx1 * dx > 0) and (
                    min(abs(dx0), abs(dx1)) >= 0.25 * max(abs(dx0), abs(dx1), 1e-6)
                )
                if clipped_margin or both_edges_same:
                    anim = "slide_left" if dx < 0 else "slide_right"
                    conf = min(0.95, 0.65 + 0.25 * min(1.0, abs(norm_dx)))

            # 3. Wipe reveal (one axis expands while opposite edge stays pinned and contrast is high)
            if anim == "unknown" and c_first >= 0.50:
                horiz_wipe = (
                    w_growth >= 0.24
                    and abs(h_growth) <= 0.20
                    and min(abs(dx0), abs(dx1)) <= max(2.5, 0.22 * max(abs(dx0), abs(dx1), 1e-6))
                )
                vert_wipe = (
                    h_growth >= 0.24
                    and abs(w_growth) <= 0.20
                    and min(abs(dy0), abs(dy1)) <= max(2.5, 0.22 * max(abs(dy0), abs(dy1), 1e-6))
                )
                if horiz_wipe or vert_wipe:
                    anim = "wipe_reveal"
                    conf = min(0.92, 0.65 + 0.25 * max(w_growth, h_growth))

            # 4. Pop / Scale (both width & height expand around stable centroid with opaque active core)
            if anim == "unknown":
                stable_center = abs(dx) <= max(6.0, 0.25 * steady_bw) and abs(dy) <= max(6.0, 0.25 * steady_bh)
                if stable_center and w_growth >= 0.18 and h_growth >= 0.18 and area_growth >= 0.20 and c_first >= 0.45:
                    anim = "pop_scale"
                    conf = min(0.94, 0.65 + 0.25 * min(1.0, (w_growth + h_growth) * 0.6))

            # 5. Fade (intensity/contrast ramps smoothly while footprint stays stable or already wide)
            if anim == "unknown" and (
                c_ramp >= 0.18 or (int_ramp >= 0.30 and bw_first / steady_bw >= 0.60 and bh_first / steady_bh >= 0.60)
            ):
                anim = "fade"
                conf = min(0.93, 0.62 + 0.28 * min(1.0, max(c_ramp, int_ramp)))

            # 6. Soft fallbacks for borderline cases
            if anim == "unknown":
                if w_growth >= 0.15 and h_growth >= 0.15 and area_growth >= 0.18:
                    anim = "pop_scale"
                    conf = 0.55
                elif int_ramp >= 0.22:
                    anim = "fade"
                    conf = 0.52

    # Flip slide directions back to forward-time semantics when analyzing exit bursts.
    if is_out and anim in _SLIDE_FLIP:
        anim = _SLIDE_FLIP[anim]

    if anim not in ANIM_TYPES or anim == "unknown":
        return _unknown_result(prev_absent, settle_idx)

    # Anchor transition timing near expected target_t (within ±window_s).
    if target_t is not None:
        t_lo, t_hi = bnds[0], bnds[1]
        burst_span = max(0.2, float(timestamps[-1] - timestamps[0]))
        anchor_tol = max(0.15, float(window_s)) if window_s is not None else max(0.30, 0.55 * burst_span)
        if t_lo <= target_t <= t_hi:
            dist_to_target = 0.0
        else:
            dist_to_target = min(abs(target_t - t_lo), abs(target_t - t_hi))
        if dist_to_target > anchor_tol + 1e-6:
            return _unknown_result(prev_absent, settle_idx)
        if dist_to_target > 0.65 * anchor_tol:
            conf *= max(0.5, 1.0 - 0.5 * (dist_to_target / anchor_tol))

    return {
        "anim": anim,
        "bounds": bnds,
        "duration_ms": dur_ms,
        "confidence": round(max(0.0, min(1.0, conf)), 3),
        "present_frame_idx": present_fwd_idx,
        "bg_frame_idx": bg_fwd_idx,
    }


def _build_untracked_track(
    *,
    media_id: str,
    idx: int,
    ev: dict[str, Any],
    bbox_norm: tuple[float, float, float, float] | None,
    status: str,
    method: str,
) -> dict[str, Any]:
    t0, t1 = float(ev["_t0"]), float(ev["_t1"])
    return {
        "id": scoped_id(media_id, "txt", idx),
        "text": str(ev.get("text") or "").strip(),
        "role": str(ev["_role"]),
        "interval": make_interval(t0, t1),
        "bbox": list(bbox_norm) if bbox_norm is not None else None,
        "enter_bounds": None,
        "exit_bounds": None,
        "anim_in": "unknown",
        "anim_out": "unknown",
        "enter_duration_ms": None,
        "exit_duration_ms": None,
        "fg_hex": None,
        "bg_hex": None,
        "contrast_ratio": None,
        "confidence": 0.0,
        "decoded": False,
        "classified": False,
        "tracked": False,
        "status": status,
        "method": method,
        "evidence_origin": "tool_measured",
    }


def track_text_animations(
    video_path: Path | None,
    text_events: list[dict[str, Any]],
    *,
    media_id: str,
    duration_s: float,
    ffmpeg: str = "ffmpeg",
    max_tracks: int = 80,
    burst_fps: float = 12.0,
    window_s: float = 0.5,
) -> dict[str, Any]:
    """Track enter/exit animations and contrast for prioritized text events using burst FFmpeg decodes."""
    burst_fps = max(2.0, float(burst_fps))
    window_s = max(0.1, float(window_s))
    duration_s = max(0.0, float(duration_s))
    method = (
        "ffmpeg_burst_12fps_numpy"
        if abs(burst_fps - 12.0) < 1e-6
        else f"ffmpeg_burst_{round(burst_fps)}fps_numpy"
    )

    warnings: list[str] = []
    if not text_events:
        return {
            "schema_version": SCHEMA_VERSION,
            "method": method,
            "status": "empty",
            "burst_fps": burst_fps,
            "window_s": window_s,
            "eligible_count": 0,
            "decoded_count": 0,
            "decoded_coverage": 0.0,
            "classified_count": 0,
            "classified_coverage": 0.0,
            "tracked_count": 0,
            "coverage": 0.0,
            "anim_in_counts": {},
            "anim_out_counts": {},
            "tracks": [],
            "untracked_windows": [],
            "warnings": warnings,
        }

    # Probe video first (if available) so pixel-space bboxes can also be normalized accurately.
    video_exists = video_path is not None and Path(video_path).is_file()
    ffmpeg_bin = _resolve_ffmpeg_bin(ffmpeg) if video_exists else None
    src_w, src_h = 0, 0
    decode_w, decode_h = 640, 360
    can_decode = False

    if not video_exists:
        warnings.append("Video file missing or None; text animation tracking skipped without fabricating anim types.")
    elif ffmpeg_bin is None:
        warnings.append(f"FFmpeg executable '{ffmpeg}' not found; text animation tracking degraded to anchor_only.")
    else:
        dims = _probe_video_dimensions(Path(video_path), ffmpeg_bin)  # type: ignore[arg-type]
        if dims is not None:
            src_w, src_h = dims
            decode_w, decode_h = _compute_decode_size(src_w, src_h, max_edge=480)
            can_decode = True
        else:
            warnings.append("Failed to probe video dimensions via ffprobe/ffmpeg; degraded to anchor_only.")

    # Normalize bboxes across all input text events to determine eligible pool.
    eligible_events: list[dict[str, Any]] = []
    no_bbox_count = 0
    for ev in text_events:
        if not isinstance(ev, dict) or not str(ev.get("text") or "").strip():
            continue
        raw_box = ev.get("bbox") if ev.get("bbox") is not None else (ev.get("bbox_median") or ev.get("box"))
        norm_box = normalize_bbox(raw_box, src_w, src_h, bbox_format=ev.get("bbox_format"))
        if norm_box is None:
            no_bbox_count += 1
            continue
        enriched = dict(ev)
        enriched["_norm_bbox"] = norm_box
        eligible_events.append(enriched)

    if no_bbox_count > 0:
        warnings.append(f"{no_bbox_count} text event(s) lacked valid bbox and were excluded from burst tracking.")

    # Deduplicate eligible events to compute true eligible_count before capping at max_tracks.
    all_dedup_eligible = select_priority_events(
        eligible_events,
        duration_s=duration_s,
        max_tracks=max(1, len(eligible_events)),
    )
    eligible_count = len(all_dedup_eligible)
    selected = select_priority_events(eligible_events, duration_s=duration_s, max_tracks=max_tracks)

    if eligible_count > len(selected):
        warnings.append(
            f"Capped burst tracking to {len(selected)}/{eligible_count} prioritized text events (max_tracks={max_tracks})."
        )

    if not can_decode or not selected:
        status_label = "skipped_no_video" if not video_exists else ("empty" if not selected else "anchor_only")
        skipped_tracks = [
            _build_untracked_track(
                media_id=media_id,
                idx=idx,
                ev=ev,
                bbox_norm=ev.get("_norm_bbox"),
                status=status_label,
                method=method,
            )
            for idx, ev in enumerate(selected, start=1)
        ]
        skipped_windows = [
            {
                "track_id": tr["id"],
                "interval": tr["interval"],
                "reason": status_label,
            }
            for tr in skipped_tracks
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "method": method,
            "status": status_label,
            "burst_fps": burst_fps,
            "window_s": window_s,
            "eligible_count": eligible_count,
            "decoded_count": 0,
            "decoded_coverage": 0.0,
            "classified_count": 0,
            "classified_coverage": 0.0,
            "tracked_count": 0,
            "coverage": 0.0,
            "anim_in_counts": dict(Counter(t["anim_in"] for t in skipped_tracks)),
            "anim_out_counts": dict(Counter(t["anim_out"] for t in skipped_tracks)),
            "tracks": skipped_tracks,
            "untracked_windows": skipped_windows,
            "warnings": warnings,
        }

    # Build enter/exit burst windows for every selected event and merge overlapping spans.
    eff_dur = duration_s if duration_s > 0.0 else max(ev["_t1"] for ev in selected) + window_s
    burst_reqs: list[tuple[int, str, float, float, float]] = []
    raw_windows: list[tuple[float, float]] = []

    for idx, ev in enumerate(selected):
        t0 = float(ev["_t0"])
        t1 = float(ev["_t1"])
        in_lo = max(0.0, t0 - window_s)
        in_hi = min(eff_dur, t0 + window_s)
        if in_hi - in_lo < 0.20 and eff_dur > 0.0:
            in_hi = min(eff_dur, in_lo + 0.25)
        out_lo = max(0.0, t1 - window_s)
        out_hi = min(eff_dur, t1 + window_s)
        if out_hi - out_lo < 0.20 and eff_dur > 0.0:
            out_lo = max(0.0, out_hi - 0.25)

        burst_reqs.append((idx, "in", in_lo, in_hi, t0))
        burst_reqs.append((idx, "out", out_lo, out_hi, t1))
        if in_hi > in_lo:
            raw_windows.append((in_lo, in_hi))
        if out_hi > out_lo:
            raw_windows.append((out_lo, out_hi))

    merged_spans = merge_burst_windows(raw_windows, merge_gap_s=0.60, max_span_s=8.0)

    # Decode consolidated spans in parallel (bounded ffmpeg workers) for speed.
    assert video_path is not None and ffmpeg_bin is not None
    vpath = Path(video_path)

    def _decode_one(span: tuple[float, float]) -> tuple[np.ndarray, np.ndarray] | None:
        return _decode_span_rgb24(
            vpath,
            ffmpeg_bin,
            span_start=span[0],
            span_end=span[1],
            burst_fps=burst_fps,
            decode_w=decode_w,
            decode_h=decode_h,
        )

    decoded_spans: list[tuple[np.ndarray, np.ndarray] | None]
    if len(merged_spans) <= 2:
        decoded_spans = [_decode_one(sp) for sp in merged_spans]
    else:
        workers = max(2, min(6, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            decoded_spans = list(pool.map(_decode_one, merged_spans))

    def _slice_frames_for_window(lo_s: float, hi_s: float) -> tuple[np.ndarray, np.ndarray] | None:
        for sp_idx, (sp_lo, sp_hi) in enumerate(merged_spans):
            if lo_s >= sp_lo - 0.05 and hi_s <= sp_hi + 0.05:
                dec = decoded_spans[sp_idx]
                if dec is None:
                    return None
                frames, ts = dec
                mask = (ts >= lo_s - 0.04) & (ts <= hi_s + 0.04)
                if int(np.sum(mask)) >= 2:
                    return frames[mask], ts[mask]
        return None

    in_results: dict[int, tuple[dict[str, Any], tuple[str, str, float]]] = {}
    out_results: dict[int, tuple[dict[str, Any], tuple[str, str, float]]] = {}

    for ev_idx, phase, lo_s, hi_s, target_t in burst_reqs:
        sliced = _slice_frames_for_window(lo_s, hi_s)
        if sliced is None:
            continue
        sub_frames, sub_ts = sliced
        bbox_norm: tuple[float, float, float, float] = selected[ev_idx]["_norm_bbox"]
        res = classify_burst_animation(
            sub_frames,
            sub_ts,
            bbox_norm=bbox_norm,
            phase=phase,
            target_t=target_t,
            window_s=window_s,
        )
        colors = extract_color_and_contrast(
            sub_frames,
            bbox_norm,
            present_frame_idx=int(res["present_frame_idx"]),
            bg_frame_idx=int(res["bg_frame_idx"]),
        )
        if phase == "in":
            in_results[ev_idx] = (res, colors)
        else:
            out_results[ev_idx] = (res, colors)

    tracks: list[dict[str, Any]] = []
    untracked_windows: list[dict[str, Any]] = []
    decoded_count = 0
    classified_count = 0
    tracked_count = 0

    for idx, ev in enumerate(selected):
        t0, t1 = float(ev["_t0"]), float(ev["_t1"])
        bbox_norm = ev["_norm_bbox"]
        in_pair = in_results.get(idx)
        out_pair = out_results.get(idx)

        if in_pair is None and out_pair is None:
            tr = _build_untracked_track(
                media_id=media_id,
                idx=idx + 1,
                ev=ev,
                bbox_norm=bbox_norm,
                status="decode_failed",
                method=method,
            )
            tracks.append(tr)
            untracked_windows.append({
                "track_id": tr["id"],
                "interval": tr["interval"],
                "reason": "decode_failed",
            })
            continue

        decoded_count += 1
        in_res = in_pair[0] if in_pair is not None else None
        out_res = out_pair[0] if out_pair is not None else None
        fg_hex, bg_hex, contrast_ratio = (
            in_pair[1] if in_pair is not None else out_pair[1]  # type: ignore[index]
        )

        anim_in = str(in_res["anim"]) if in_res is not None else "unknown"
        anim_out = str(out_res["anim"]) if out_res is not None else "unknown"
        is_classified = (anim_in != "unknown") or (anim_out != "unknown")

        if is_classified:
            classified_count += 1
            tracked_count += 1
            track_status = "tracked"
            valid_confs = [
                float(r["confidence"])
                for r in (in_res, out_res)
                if r is not None and str(r.get("anim") or "unknown") != "unknown"
            ]
            mean_conf = round(sum(valid_confs) / len(valid_confs), 3) if valid_confs else 0.0
        else:
            track_status = "decoded_unclassified"
            mean_conf = 0.0

        track_id = scoped_id(media_id, "txt", idx + 1)
        interval_obj = make_interval(t0, t1)
        tracks.append({
            "id": track_id,
            "text": str(ev.get("text") or "").strip(),
            "role": str(ev["_role"]),
            "interval": interval_obj,
            "bbox": list(bbox_norm),
            "enter_bounds": in_res["bounds"] if in_res is not None else None,
            "exit_bounds": out_res["bounds"] if out_res is not None else None,
            "anim_in": anim_in,
            "anim_out": anim_out,
            "enter_duration_ms": int(in_res["duration_ms"]) if in_res is not None else None,
            "exit_duration_ms": int(out_res["duration_ms"]) if out_res is not None else None,
            "fg_hex": fg_hex,
            "bg_hex": bg_hex,
            "contrast_ratio": contrast_ratio,
            "confidence": mean_conf,
            "decoded": True,
            "classified": is_classified,
            "tracked": is_classified,
            "status": track_status,
            "method": method,
            "evidence_origin": "tool_measured",
        })
        if not is_classified:
            untracked_windows.append({
                "track_id": track_id,
                "interval": interval_obj,
                "reason": "decoded_unclassified",
            })

    # Audit unbudgeted eligible events (beyond max_tracks) in untracked_windows.
    selected_keys = {
        (" ".join(str(e.get("text") or "").lower().split()), round(float(e["_t0"]), 2), round(float(e["_t1"]), 2))
        for e in selected
    }
    for ev in all_dedup_eligible:
        k = (" ".join(str(ev.get("text") or "").lower().split()), round(float(ev["_t0"]), 2), round(float(ev["_t1"]), 2))
        if k not in selected_keys:
            untracked_windows.append({
                "track_id": None,
                "text": str(ev.get("text") or "").strip()[:32],
                "interval": make_interval(float(ev["_t0"]), float(ev["_t1"])),
                "reason": "excluded_by_max_tracks_budget",
            })

    decoded_coverage = round(decoded_count / eligible_count, 4) if eligible_count > 0 else 0.0
    classified_coverage = round(classified_count / eligible_count, 4) if eligible_count > 0 else 0.0
    coverage = round(tracked_count / eligible_count, 4) if eligible_count > 0 else 0.0
    overall_status = (
        "ok"
        if tracked_count > 0
        else ("decoded_unclassified" if decoded_count > 0 else "anchor_only")
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "method": method,
        "status": overall_status,
        "burst_fps": burst_fps,
        "window_s": window_s,
        "eligible_count": eligible_count,
        "decoded_count": decoded_count,
        "decoded_coverage": decoded_coverage,
        "classified_count": classified_count,
        "classified_coverage": classified_coverage,
        "tracked_count": tracked_count,
        "coverage": coverage,
        "anim_in_counts": dict(Counter(t["anim_in"] for t in tracks)),
        "anim_out_counts": dict(Counter(t["anim_out"] for t in tracks)),
        "tracks": tracks,
        "untracked_windows": untracked_windows,
        "warnings": warnings,
    }
