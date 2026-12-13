"""Craft-level motion, scale, edge-bleed, and infinite-canvas forensics (`rea-studio craft-scan`).

Directly implements the 4 P0 engineering measurements exposed by 1:1 Etude replication:
- G1: Intra-shot sub-beat entry timings & spatial zone (`left/center/right`, `top/bottom`)
- G2: Continuous camera motion rate via 4-quadrant FFT phase correlation (`scale_rate_pct_per_sec`, `pan_px_per_sec_1080p`)
- G3: Infinite-canvas multi-station rail segmentation (`dwell -> pan -> dwell` stations)
- G8: Hero visual fill ratio, intentional edge-bleed detection, hero band height % of 1080p,
      and background texture liveliness std dev (flat solid color vs textured paper/grain).

All metrics are deterministic tool measurements (`〔工具测量〕`) designed to feed directly into
Remotion / `studio_kit` production parameters.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from video_rea_studio.config import Toolchain, discover_toolchain
from video_rea_studio.qa_engine import probe_av_streams


def _hann2d(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    return np.outer(wy, wx)


def _phase_corr_shift(prev_patch: np.ndarray, curr_patch: np.ndarray) -> tuple[float, float, float]:
    """Compute sub-pixel `(dx, dy, confidence)` shift from `prev_patch` to `curr_patch` via 2D FFT."""
    h, w = prev_patch.shape
    if h < 16 or w < 16:
        return 0.0, 0.0, 0.0
    a = prev_patch.astype(np.float32) - float(prev_patch.mean())
    b = curr_patch.astype(np.float32) - float(curr_patch.mean())
    if float(a.std()) < 1.5 or float(b.std()) < 1.5:
        return 0.0, 0.0, 0.0

    win = _hann2d(h, w)
    fa = np.fft.rfft2(a * win)
    fb = np.fft.rfft2(b * win)
    cross = fb * np.conj(fa)
    mag = np.abs(cross)
    cross = cross / np.maximum(mag, 1e-6)
    corr = np.fft.irfft2(cross, s=(h, w))

    peak_idx = int(np.argmax(corr))
    py, px = divmod(peak_idx, w)
    peak_val = float(corr[py, px])

    # Parabolic sub-pixel refinement around periodic peak
    def _refine(v_m: float, v_0: float, v_p: float) -> float:
        denom = v_m - 2.0 * v_0 + v_p
        if abs(denom) < 1e-7:
            return 0.0
        delta = 0.5 * (v_m - v_p) / denom
        return max(-0.5, min(0.5, delta))

    dx_sub = _refine(float(corr[py, (px - 1) % w]), peak_val, float(corr[py, (px + 1) % w]))
    dy_sub = _refine(float(corr[(py - 1) % h, px]), peak_val, float(corr[(py + 1) % h, px]))

    sx = float(px) + dx_sub
    sy = float(py) + dy_sub
    if sx > w / 2.0:
        sx -= w
    if sy > h / 2.0:
        sy -= h
    return sx, sy, peak_val


def detect_sub_beat_events(
    frames_gray: list[np.ndarray],
    sample_fps: float,
    *,
    shot_start_s: float = 0.0,
    native_fps: float = 30.0,
    min_regional_mad: float = 5.5,
    min_locality_ratio: float = 1.85,
    min_gap_s: float = 0.45,
) -> list[dict[str, Any]]:
    """G1: Detect localized mid-shot element entries across a 3x2 canvas grid."""
    if len(frames_gray) < 3 or sample_fps <= 0:
        return []
    eff_native_fps = native_fps if native_fps > 0 else 30.0

    h, w = frames_gray[0].shape
    y_mid = h // 2
    x1, x2 = w // 3, (2 * w) // 3
    zones = [
        ("top_left", (0, y_mid, 0, x1)),
        ("top_center", (0, y_mid, x1, x2)),
        ("top_right", (0, y_mid, x2, w)),
        ("bottom_left", (y_mid, h, 0, x1)),
        ("bottom_center", (y_mid, h, x1, x2)),
        ("bottom_right", (y_mid, h, x2, w)),
    ]

    pair_records: list[tuple[int, str, float, float, float]] = []
    zone_max_series: list[float] = []
    for i in range(1, len(frames_gray)):
        diff = np.abs(frames_gray[i] - frames_gray[i - 1])
        z_mads: dict[str, float] = {}
        for zname, (ya, yb, xa, xb) in zones:
            z_mads[zname] = float(diff[ya:yb, xa:xb].mean())
        vals = list(z_mads.values())
        best_zone = max(z_mads, key=lambda k: z_mads[k])
        max_v = z_mads[best_zone]
        med_v = float(np.median(vals))
        changed_pct = float(np.mean(diff > 18.0) * 100.0)
        zone_max_series.append(max_v)
        pair_records.append((i, best_zone, max_v, med_v, changed_pct))

    shot_med_peak = float(np.median(zone_max_series)) if zone_max_series else 0.0
    events: list[dict[str, Any]] = []
    last_rel_s = -999.0

    for idx, zname, max_v, med_v, changed_pct in pair_records:
        rel_s = idx / sample_fps
        # Enforce minimum spacing between localized sub-beat pops (do not blindly skip early <0.35s entries)
        if (rel_s - last_rel_s) < min_gap_s:
            continue
        locality = max_v / max(med_v, 0.8)
        is_localized_pop = (
            max_v >= max(min_regional_mad, shot_med_peak * 1.45)
            and locality >= min_locality_ratio
            and changed_pct < 68.0
        )
        if is_localized_pop:
            horiz = "left" if "left" in zname else ("right" if "right" in zname else "center")
            events.append(
                {
                    "t_s": round(shot_start_s + rel_s, 2),
                    "rel_s": round(rel_s, 2),
                    "native_fps": round(eff_native_fps, 3),
                    "enter_frame_native": round(rel_s * eff_native_fps),
                    "enter_frame_60fps": round(rel_s * 60.0),
                    "zone": zname,
                    "column": horiz,
                    "regional_mad": round(max_v, 2),
                    "locality_ratio": round(locality, 2),
                    "changed_area_pct": round(changed_pct, 1),
                }
            )
            last_rel_s = rel_s
    return events


def estimate_camera_motion_series(
    frames_gray: list[np.ndarray],
    sample_fps: float,
    *,
    ref_width: int = 1920,
    ref_height: int = 1080,
) -> dict[str, Any]:
    """G2: Estimate continuous pan velocity & zoom/dolly scale rate via 4-quadrant FFT phase correlation."""
    if len(frames_gray) < 2 or sample_fps <= 0:
        return {
            "camera_mode": "static",
            "median_scale_rate_pct_per_sec": 0.0,
            "suggested_scale_range": [1.0, 1.0],
            "median_pan_x_px_per_sec_1080p": 0.0,
            "median_pan_y_px_per_sec_1080p": 0.0,
            "total_pan_x_px_1080p": 0.0,
            "total_pan_y_px_1080p": 0.0,
            "pan_x_series_px_per_sec": [],
            "pan_y_series_px_per_sec": [],
            "scale_rate_series_pct_per_sec": [],
        }

    h, w = frames_gray[0].shape
    my, mx = h // 2, w // 2
    scale_x = ref_width / float(w)
    scale_y = ref_height / float(h)
    span_x = float(mx)
    span_y = float(my)

    pan_x_series: list[float] = []
    pan_y_series: list[float] = []
    scale_series: list[float] = []

    for i in range(1, len(frames_gray)):
        prev_f, curr_f = frames_gray[i - 1], frames_gray[i]
        q_tl = _phase_corr_shift(prev_f[:my, :mx], curr_f[:my, :mx])
        q_tr = _phase_corr_shift(prev_f[:my, mx:], curr_f[:my, mx:])
        q_bl = _phase_corr_shift(prev_f[my:, :mx], curr_f[my:, :mx])
        q_br = _phase_corr_shift(prev_f[my:, mx:], curr_f[my:, mx:])

        quads = [q_tl, q_tr, q_bl, q_br]
        valid = [q for q in quads if q[2] >= 0.06]
        if not valid:
            pan_x_series.append(0.0)
            pan_y_series.append(0.0)
            scale_series.append(0.0)
            continue

        # Image shift (dx, dy): camera panning RIGHT moves image content LEFT (dx < 0),
        # so camera_pan_x = -dx. When all 4 quadrants are valid, symmetric radial zoom cancels in mean.
        if all(q[2] >= 0.06 for q in quads):
            dx_global = float(np.mean([q[0] for q in quads]))
            dy_global = float(np.mean([q[1] for q in quads]))
            div_x = ((q_tr[0] - q_tl[0]) + (q_br[0] - q_bl[0])) / (2.0 * max(1.0, span_x))
            div_y = ((q_bl[1] - q_tl[1]) + (q_br[1] - q_tr[1])) / (2.0 * max(1.0, span_y))
            sr_pct = 0.5 * (div_x + div_y) * sample_fps * 100.0
            sr_pct = max(-35.0, min(35.0, sr_pct))
        else:
            dx_global = float(np.median([q[0] for q in valid]))
            dy_global = float(np.median([q[1] for q in valid]))
            sr_pct = 0.0

        pan_x_ps = -dx_global * scale_x * sample_fps
        pan_y_ps = -dy_global * scale_y * sample_fps

        pan_x_series.append(round(pan_x_ps, 1))
        pan_y_series.append(round(pan_y_ps, 1))
        scale_series.append(round(sr_pct, 2))

    dur_s = (len(frames_gray) - 1) / sample_fps
    med_sr = round(float(np.median(scale_series)), 2) if scale_series else 0.0
    med_px = round(float(np.median(pan_x_series)), 1) if pan_x_series else 0.0
    med_py = round(float(np.median(pan_y_series)), 1) if pan_y_series else 0.0
    tot_px = round(float(np.sum(pan_x_series) / sample_fps), 1)
    tot_py = round(float(np.sum(pan_y_series) / sample_fps), 1)

    zoom_edge_disp = abs(med_sr / 100.0) * dur_s * (ref_width * 0.5)
    if abs(tot_px) >= 180.0 and abs(tot_px) >= abs(tot_py) * 1.4 and abs(tot_px) > zoom_edge_disp * 1.2:
        mode = "pan_right" if tot_px > 0 else "pan_left"
    elif abs(tot_py) >= 140.0 and abs(tot_py) > abs(tot_px) * 1.4 and abs(tot_py) > zoom_edge_disp * 1.2:
        mode = "tilt_down" if tot_py > 0 else "tilt_up"
    elif med_sr >= 1.2:
        mode = "dolly_in"
    elif med_sr <= -1.2:
        mode = "dolly_out"
    elif abs(med_px) >= 25.0 or abs(med_py) >= 20.0 or abs(med_sr) >= 0.5:
        mode = "micro_drift"
    else:
        mode = "static"

    end_scale = round(max(0.70, min(1.85, 1.0 + (med_sr / 100.0) * dur_s)), 3)
    suggested_range = [round(1.0 / end_scale, 3), 1.0] if med_sr <= -1.2 and end_scale > 0 else [1.0, end_scale]

    return {
        "camera_mode": mode,
        "median_scale_rate_pct_per_sec": med_sr,
        "suggested_scale_range": suggested_range,
        "median_pan_x_px_per_sec_1080p": med_px,
        "median_pan_y_px_per_sec_1080p": med_py,
        "total_pan_x_px_1080p": tot_px,
        "total_pan_y_px_1080p": tot_py,
        "pan_x_series_px_per_sec": pan_x_series,
        "pan_y_series_px_per_sec": pan_y_series,
        "scale_rate_series_pct_per_sec": scale_series,
    }


def detect_rail_stations(
    pan_x_series: list[float],
    pan_y_series: list[float],
    sample_fps: float,
    *,
    shot_start_s: float = 0.0,
    native_fps: float = 30.0,
    pan_speed_threshold_px_s: float = 110.0,
    min_pan_displacement_px: float = 160.0,
) -> dict[str, Any]:
    """G3: Segment an infinite-canvas shot into alternating `dwell -> pan -> dwell` rail stations."""
    if len(pan_x_series) < 6 or sample_fps <= 0:
        return {"is_infinite_canvas_rail": False, "axis": None, "station_count": 0, "rail_stations": []}
    eff_native_fps = native_fps if native_fps > 0 else 30.0

    tot_x = float(np.sum(np.abs(pan_x_series)) / sample_fps)
    tot_y = float(np.sum(np.abs(pan_y_series)) / sample_fps)
    axis = "horizontal" if tot_x >= tot_y else "vertical"
    vel = np.asarray(pan_x_series if axis == "horizontal" else pan_y_series, dtype=np.float32)

    # Light 3-tap smoothing to prevent 1-frame noise breaks
    if len(vel) >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        smooth = np.convolve(vel, kernel, mode="same")
    else:
        smooth = vel

    # Find contiguous sustained panning intervals
    pan_spans: list[tuple[int, int, float]] = []
    cur_start: int | None = None
    cur_sign = 0
    for idx, v in enumerate(smooth):
        sgn = 1 if v >= pan_speed_threshold_px_s else (-1 if v <= -pan_speed_threshold_px_s else 0)
        if sgn != 0 and (cur_start is None or sgn == cur_sign):
            if cur_start is None:
                cur_start = idx
                cur_sign = sgn
        else:
            if cur_start is not None:
                disp = float(np.sum(vel[cur_start:idx]) / sample_fps)
                if abs(disp) >= min_pan_displacement_px:
                    pan_spans.append((cur_start, idx, disp))
                cur_start = idx if sgn != 0 else None
                cur_sign = sgn
    if cur_start is not None:
        disp = float(np.sum(vel[cur_start:]) / sample_fps)
        if abs(disp) >= min_pan_displacement_px:
            pan_spans.append((cur_start, len(vel), disp))

    if not pan_spans:
        return {"is_infinite_canvas_rail": False, "axis": None, "station_count": 0, "rail_stations": []}

    stations: list[dict[str, Any]] = []
    prev_end_idx = 0
    total_len = len(vel)
    for s_idx, (p_start, p_end, disp) in enumerate(pan_spans, 1):
        d_start = prev_end_idx / sample_fps
        d_end = p_start / sample_fps
        direction = (
            ("right" if disp > 0 else "left")
            if axis == "horizontal"
            else ("down" if disp > 0 else "up")
        )
        stations.append(
            {
                "station_idx": s_idx,
                "dwell_start_rel_s": round(d_start, 2),
                "dwell_end_rel_s": round(d_end, 2),
                "dwell_start_abs_s": round(shot_start_s + d_start, 2),
                "native_fps": round(eff_native_fps, 3),
                "hold_end_frame_native": round(d_end * eff_native_fps),
                "hold_end_frame_60fps": round(d_end * 60.0),
                "pan_to_next_duration_s": round((p_end - p_start) / sample_fps, 2),
                "pan_displacement_px_1080p": round(disp, 1),
                "pan_direction": direction,
            }
        )
        prev_end_idx = p_end

    # Final destination station after last pan
    last_start = prev_end_idx / sample_fps
    last_end = total_len / sample_fps
    stations.append(
        {
            "station_idx": len(stations) + 1,
            "dwell_start_rel_s": round(last_start, 2),
            "dwell_end_rel_s": round(last_end, 2),
            "dwell_start_abs_s": round(shot_start_s + last_start, 2),
            "native_fps": round(eff_native_fps, 3),
            "hold_end_frame_native": round(last_end * eff_native_fps),
            "hold_end_frame_60fps": round(last_end * 60.0),
            "pan_to_next_duration_s": 0.0,
            "pan_displacement_px_1080p": 0.0,
            "pan_direction": None,
        }
    )

    return {
        "is_infinite_canvas_rail": True,
        "axis": axis,
        "station_count": len(stations),
        "rail_stations": stations,
    }


def measure_visual_scale_and_bleed(
    frame_rgb: np.ndarray,
    *,
    subtitle_strip_ratio: float = 0.14,
) -> dict[str, Any]:
    """G8: Measure hero foreground fill ratio, intentional edge bleed, hero band height %, and bg texture std."""
    h_full, w, _ = frame_rgb.shape
    h = max(24, round(h_full * (1.0 - max(0.0, min(0.35, subtitle_strip_ratio)))))
    crop = frame_rgb[:h, :, :].astype(np.float32)

    gray = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy

    # Estimate background color from low-gradient interior pixels (immune to vignette borders & split-screens).
    my = min(h // 10, max(2, h // 24))
    mx = min(w // 10, max(2, w // 24))
    if h - 2 * my >= 12 and w - 2 * mx >= 12:
        inner_crop = crop[my : h - my, mx : w - mx]
        inner_grad = grad[my : h - my, mx : w - mx]
    else:
        inner_crop = crop
        inner_grad = grad

    low_grad_thresh = max(12.0, float(np.percentile(inner_grad, 50)))
    low_grad_mask = inner_grad <= low_grad_thresh
    cand = inner_crop[low_grad_mask]
    if len(cand) < 16:
        cand = inner_crop.reshape(-1, 3)

    q_rgb = np.clip((cand // 16.0).astype(np.int32), 0, 15)
    bin_ids = q_rgb[:, 0] * 256 + q_rgb[:, 1] * 16 + q_rgb[:, 2]
    uniq_bins, counts = np.unique(bin_ids, return_counts=True)
    top_bin = int(uniq_bins[int(np.argmax(counts))])
    top_center = np.array(
        [
            ((top_bin // 256) % 16) * 16 + 8,
            ((top_bin // 16) % 16) * 16 + 8,
            (top_bin % 16) * 16 + 8,
        ],
        dtype=np.float32,
    )
    cluster_mask = np.max(np.abs(cand - top_center.reshape(1, 3)), axis=1) <= 24.0
    bg_pool = cand[cluster_mask] if int(cluster_mask.sum()) >= 16 else cand
    bg_rgb = np.median(bg_pool, axis=0)
    color_dist = np.linalg.norm(crop - bg_rgb.reshape(1, 1, 3), axis=2)

    fg_mask = (color_dist > 34.0) | (grad > 28.0)
    fg_area_pct = round(float(np.mean(fg_mask) * 100.0), 1)

    ys, xs = np.where(fg_mask)
    if len(xs) >= 20:
        x_lo, x_hi = float(np.percentile(xs, 2)), float(np.percentile(xs, 98))
        y_lo, y_hi = float(np.percentile(ys, 2)), float(np.percentile(ys, 98))
        bbox_w_pct = round(max(0.0, (x_hi - x_lo) / w * 100.0), 1)
        bbox_h_pct = round(max(0.0, (y_hi - y_lo) / h_full * 100.0), 1)
    else:
        bbox_w_pct = 0.0
        bbox_h_pct = 0.0

    # Intentional edge bleed: strong foreground touching >= 18% of left/right/top edges
    edge_bleed: list[str] = []
    if float(np.mean(fg_mask[:, : max(3, w // 80)])) >= 0.18:
        edge_bleed.append("left")
    if float(np.mean(fg_mask[:, -max(3, w // 80) :])) >= 0.18:
        edge_bleed.append("right")
    if float(np.mean(fg_mask[: max(3, h // 60), :])) >= 0.22:
        edge_bleed.append("top")

    # Estimate tallest contiguous high-contrast foreground horizontal band (hero headline/number height %)
    row_density = np.mean(fg_mask, axis=1)
    active_rows = row_density >= 0.08
    max_band_px = 0
    cur_band = 0
    for flag in active_rows:
        if flag:
            cur_band += 1
            max_band_px = max(max_band_px, cur_band)
        else:
            cur_band = 0
    hero_band_pct = round(max_band_px / float(h_full) * 100.0, 1)
    est_hero_px_1080 = round(hero_band_pct * 10.8)

    # Background texture liveliness: median std dev inside 8x8 blocks that are mostly background
    bg_mask = ~fg_mask
    patch_stds: list[float] = []
    for py in range(0, h - 8, 8):
        for px in range(0, w - 8, 8):
            if float(np.mean(bg_mask[py : py + 8, px : px + 8])) >= 0.85:
                patch_stds.append(float(gray[py : py + 8, px : px + 8].std()))
    bg_tex_std = round(float(np.median(patch_stds)), 2) if patch_stds else 0.0

    return {
        "foreground_area_pct": fg_area_pct,
        "foreground_bbox_width_pct": bbox_w_pct,
        "foreground_bbox_height_pct": bbox_h_pct,
        "edge_bleed_sides": edge_bleed,
        "hero_band_height_pct": hero_band_pct,
        "estimated_hero_height_px_1080p": est_hero_px_1080,
        "bg_texture_std": bg_tex_std,
        "bg_texture_class": "clean_matte" if bg_tex_std < 1.2 else ("subtle_texture" if bg_tex_std < 4.0 else "rich_texture"),
    }


def _load_shot_windows(
    shots_source: Path | None,
    duration_s: float,
    *,
    clip_offset_s: float = 0.0,
    native_fps: float = 30.0,
) -> list[dict[str, Any]]:
    """Load shot windows from breakdown.json, timeline.json, or fallback to uniform 5s windows."""
    windows: list[dict[str, Any]] = []
    eff_default_fps = native_fps if native_fps > 0 else 30.0
    if shots_source and shots_source.is_file():
        raw = json.loads(shots_source.read_text(encoding="utf-8"))
        src_fps = (raw.get("source") or {}).get("fps") if isinstance(raw.get("source"), dict) else None
        fps = float(raw.get("fps") or src_fps or eff_default_fps)
        for idx, sh in enumerate(raw.get("shots") or [], 1):
            if "startFrame" in sh and "endFrame" in sh:
                s = float(sh["startFrame"]) / fps
                e = float(sh["endFrame"]) / fps
            else:
                s = float(sh.get("start_s") if "start_s" in sh else sh.get("start", 0.0))
                e = float(sh.get("end_s") if "end_s" in sh else sh.get("end", 0.0))
            s_rel = max(0.0, s - clip_offset_s)
            e_rel = min(duration_s, e - clip_offset_s)
            # Keep sub-second rapid flash cuts >= 0.15s (e.g. 0.20s flash cuts)
            if e_rel >= s_rel + 0.15 - 1e-6:
                windows.append(
                    {
                        "shot": str(sh.get("shot") or sh.get("id") or f"shot_{idx:02d}"),
                        "start_s": round(s_rel, 3),
                        "end_s": round(e_rel, 3),
                        "duration_s": round(e_rel - s_rel, 3),
                    }
                )
    if not windows:
        t = 0.0
        idx = 1
        while t < duration_s - 0.15:
            t_end = min(duration_s, t + 5.0)
            windows.append(
                {
                    "shot": f"seg_{idx:02d}",
                    "start_s": round(t, 3),
                    "end_s": round(t_end, 3),
                    "duration_s": round(t_end - t, 3),
                }
            )
            t = t_end
            idx += 1
    return windows


def render_craft_markdown(report: dict[str, Any]) -> str:
    """Render concise engineering craft forensics Markdown (`〔工具测量〕`)."""
    sm = report["summary"]
    clean_matte_cnt = sm.get("clean_matte_bg_shots_count", sm.get("flat_bg_shots_count", 0))
    lines = [
        f"# 视觉工艺与镜头运动法医报告 · `{Path(report['video_path']).name}`",
        "",
        "> 全部指标均为 `〔工具测量〕` 原始实测，覆盖 G1（子拍入场）、G2（运镜速率）、G3（无限画布轨道）、G8（占屏比/出血/纹理活度）。",
        "",
        "## 一、全片工艺汇总 `〔工具测量〕`",
        "",
        f"- 扫描镜头数：`{sm['shots_analyzed']}` | 检出镜内子拍入场：`{sm['total_sub_beat_events']}` 次 | 检出无限画布多站轨道：`{sm['rail_shots_count']}` 镜",
        f"- 主体占屏宽中位数：**`{sm['median_bbox_width_pct']}%`** | 主体面积中位数：**`{sm['median_fg_area_pct']}%`** | 主视觉带高估计中位数：**`{sm['median_hero_height_px_1080p']}px`**（`1080p`）",
        f"- 带边缘出血构图镜头：`{sm['edge_bleed_shots_count']}/{sm['shots_analyzed']}` | 纯净哑光背景镜头：`{clean_matte_cnt}/{sm['shots_analyzed']}` | 背景纹理活度中位数：`{sm['median_bg_texture_std']}`",
        "",
        "## 二、逐镜工艺参数表（可直接喂给 Remotion）",
        "",
        "| 镜头 | 区间 | 运镜模式 & 速率 (`G2`) | 子拍入场 (`G1`) | 无限轨道 (`G3`) | 占屏宽 / 面积 / 估计主高 (`G8`) | 出血 & 纹理 |",
        "| :---: | :---: | :--- | :--- | :--- | :---: | :--- |",
    ]
    for sh in report["shots"]:
        cam = sh["camera_motion"]
        cam_str = f"`{cam['camera_mode']}` ({cam['median_scale_rate_pct_per_sec']:+.1f}%/s, panX={cam['total_pan_x_px_1080p']:+.0f}px)"
        subs = ", ".join(f"+{e['rel_s']}s({e['column']})" for e in sh["sub_beat_events"][:4]) or "-"
        rail = sh["rail_detection"]
        rail_str = f"{rail['station_count']}站 ({rail['axis']})" if rail["is_infinite_canvas_rail"] else "-"
        sc = sh["scale_and_bleed"]
        sc_str = f"{sc['foreground_bbox_width_pct']}% / {sc['foreground_area_pct']}% / ~{sc['estimated_hero_height_px_1080p']}px"
        bleed = "+".join(sc["edge_bleed_sides"]) or "无"
        tex = f"{bleed} · {sc['bg_texture_class']}({sc['bg_texture_std']})"
        lines.append(
            f"| `{sh['shot']}` | `{sh['start_s']:.2f}–{sh['end_s']:.2f}s` | {cam_str} | {subs} | {rail_str} | {sc_str} | {tex} |"
        )
    return "\n".join(lines).strip() + "\n"


def run_craft_scan(
    video_path: str | Path,
    *,
    shots_source: str | Path | None = None,
    clip_offset_s: float = 0.0,
    out_dir: str | Path | None = None,
    sample_fps: float = 4.0,
    subtitle_strip_ratio: float = 0.14,
    toolchain: Toolchain | None = None,
) -> dict[str, Any]:
    """Run G1/G2/G3/G8 craft forensics across all shots of a video file."""
    vp = Path(video_path).expanduser().resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"Video not found: {vp}")
    tc = toolchain or discover_toolchain()
    if not tc.ffmpeg or not tc.ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required on PATH for craft-scan.")

    streams = probe_av_streams(vp, tc.ffprobe)
    dur_s = float(streams["video_duration_s"])
    native_fps = float(streams.get("fps") or 30.0)
    if native_fps <= 0.0:
        native_fps = 30.0
    shot_windows = _load_shot_windows(
        Path(shots_source).expanduser().resolve() if shots_source else None,
        dur_s,
        clip_offset_s=clip_offset_s,
        native_fps=native_fps,
    )

    shots_out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rea_craft_") as tmp_str:
        tmp = Path(tmp_str)
        # Extract 4fps grayscale-ready frames (320x180) once for the entire clip
        f_dir = tmp / "f4"
        f_dir.mkdir()
        subprocess.run(
            [
                tc.ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(vp),
                "-vf",
                f"fps={sample_fps},scale=320:180",
                "-q:v",
                "3",
                str(f_dir / "f_%06d.jpg"),
            ],
            check=True,
        )
        all_files = sorted(f_dir.glob("f_*.jpg"))
        crop_h = max(16, round(180 * (1.0 - max(0.0, min(0.35, subtitle_strip_ratio)))))
        all_gray: list[np.ndarray] = []
        for fp in all_files:
            with Image.open(fp) as im:
                arr = np.asarray(im.convert("L"), dtype=np.float32)
                all_gray.append(arr[:crop_h, :])

        for sh in shot_windows:
            s_s, e_s = float(sh["start_s"]), float(sh["end_s"])
            i0 = max(0, min(len(all_gray) - 1, math.floor(s_s * sample_fps)))
            i1 = max(i0 + 1, min(len(all_gray), math.ceil(e_s * sample_fps)))
            sub_frames = all_gray[i0:i1]

            sub_beats = detect_sub_beat_events(
                sub_frames,
                sample_fps,
                shot_start_s=s_s,
                native_fps=native_fps,
            )
            cam_motion = estimate_camera_motion_series(sub_frames, sample_fps)
            rail = detect_rail_stations(
                cam_motion["pan_x_series_px_per_sec"],
                cam_motion["pan_y_series_px_per_sec"],
                sample_fps,
                shot_start_s=s_s,
                native_fps=native_fps,
            )

            # Sample 640x360 RGB frame at 72% into the shot (peak populated visual state)
            peak_ts = round(min(max(0.05, s_s + (e_s - s_s) * 0.72), max(0.05, dur_s - 0.05)), 3)
            peak_jpg = tmp / f"peak_{sh['shot'].replace('/', '_')}.jpg"
            subprocess.run(
                [
                    tc.ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{peak_ts:.3f}",
                    "-i",
                    str(vp),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=640:360",
                    "-q:v",
                    "2",
                    str(peak_jpg),
                ],
                check=True,
            )
            with Image.open(peak_jpg) as pim:
                rgb_arr = np.asarray(pim.convert("RGB"), dtype=np.uint8)
            scale_bleed = measure_visual_scale_and_bleed(rgb_arr, subtitle_strip_ratio=subtitle_strip_ratio)

            # Preserve compact rounded camera motion time-series for downstream forensics & easing curves
            motion_series = {
                "sample_fps": sample_fps,
                "pan_x_series_px_per_sec": [round(float(v), 1) for v in cam_motion["pan_x_series_px_per_sec"]],
                "pan_y_series_px_per_sec": [round(float(v), 1) for v in cam_motion["pan_y_series_px_per_sec"]],
                "scale_rate_series_pct_per_sec": [round(float(v), 2) for v in cam_motion["scale_rate_series_pct_per_sec"]],
            }
            cam_persisted = {
                **cam_motion,
                "pan_x_series_px_per_sec": motion_series["pan_x_series_px_per_sec"],
                "pan_y_series_px_per_sec": motion_series["pan_y_series_px_per_sec"],
                "scale_rate_series_pct_per_sec": motion_series["scale_rate_series_pct_per_sec"],
            }
            shots_out.append(
                {
                    **sh,
                    "native_fps": round(native_fps, 3),
                    "start_frame_native": round(s_s * native_fps),
                    "end_frame_native": round(e_s * native_fps),
                    "peak_sample_s": peak_ts,
                    "sub_beat_events": sub_beats,
                    "camera_motion": cam_persisted,
                    "motion_series": motion_series,
                    "rail_detection": rail,
                    "scale_and_bleed": scale_bleed,
                }
            )

    bbox_ws = [s["scale_and_bleed"]["foreground_bbox_width_pct"] for s in shots_out]
    fg_areas = [s["scale_and_bleed"]["foreground_area_pct"] for s in shots_out]
    hero_pxs = [s["scale_and_bleed"]["estimated_hero_height_px_1080p"] for s in shots_out]
    tex_stds = [s["scale_and_bleed"]["bg_texture_std"] for s in shots_out]
    clean_matte_shots = sum(1 for s in shots_out if s["scale_and_bleed"]["bg_texture_class"] == "clean_matte")

    summary = {
        "shots_analyzed": len(shots_out),
        "total_sub_beat_events": sum(len(s["sub_beat_events"]) for s in shots_out),
        "rail_shots_count": sum(1 for s in shots_out if s["rail_detection"]["is_infinite_canvas_rail"]),
        "edge_bleed_shots_count": sum(1 for s in shots_out if s["scale_and_bleed"]["edge_bleed_sides"]),
        "clean_matte_bg_shots_count": clean_matte_shots,
        "median_bbox_width_pct": round(float(np.median(bbox_ws)), 1) if bbox_ws else 0.0,
        "median_fg_area_pct": round(float(np.median(fg_areas)), 1) if fg_areas else 0.0,
        "median_hero_height_px_1080p": round(float(np.median(hero_pxs))) if hero_pxs else 0,
        "median_bg_texture_std": round(float(np.median(tex_stds)), 2) if tex_stds else 0.0,
    }

    report: dict[str, Any] = {
        "schema_version": "craft_forensics_v1",
        "source_tag": "工具测量",
        "video_path": str(vp),
        "duration_s": dur_s,
        "native_fps": round(native_fps, 3),
        "sample_fps": sample_fps,
        "summary": summary,
        "shots": shots_out,
    }

    if out_dir is not None:
        od = Path(out_dir).expanduser().resolve()
        od.mkdir(parents=True, exist_ok=True)
        (od / "craft_forensics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (od / "craft_forensics.md").write_text(render_craft_markdown(report), encoding="utf-8")
    return report
