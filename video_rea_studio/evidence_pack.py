"""Native-FPS Evidence Pack generator (`evidence_pack.py`).

Produces deterministic, native-frame-rate micro-deconstruction telemetry and multimodal review
contact strips for Carbon visual inspection:
- Native `r_frame_rate` lock + duplicate-frame pulldown cadence guard (`ingest.py`)
- Exact native-FPS streaming decode (`-fps_mode passthrough`) with O(1)-RAM pass-1 scan
- Interior-ROI (`50%x50%`) cut refinement that catches sub-second (`>=3f`) rapid flash cuts hidden
  under constant CRT/vignette borders
- Per-frame luminance envelope (`mean`, `p10`, `p50`, `p99`)
- Per-shot deterministic optical telemetry:
  - `dof_edge_over_center_ratio` (Laplacian variance outer ring vs center)
  - `scanline_pitch_px` & `scanline_mod_pct` (1D vertical luminance FFT)
  - `flat_grain_std` (median low-gradient 8x8 luma std)
  - `temporal_bg_shimmer_mad` (BC-58 consecutive steady background MAD)
  - `post_cut_2f_mad` (BC-64 first 2 post-cut frame transitions MAD)
- Auto-rendered multimodal review images:
  - `entrance_strips/shot_XX_0_15f_ruler.jpg` (cyan 1/4-grid & fixed horizontal rulers, R1/R2)
  - `cut_strips/cut_XX_pm4f.jpg` (`±4f` cut boundary strip with frame numbers & pre/post luma, R4)
  - `steady_triplets/shot_XX_20_50_80.jpg` (20%/50%/80% triplet + 2.6x gamma-boosted dark crop when luma < 50)

All measurements carry `〔工具测量〕` provenance.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .config import Toolchain, discover_toolchain
from .ingest import detect_duplicate_frame_cadence, probe_video
from .visuals import compute_sample_triplets_sec, load_font

ENTRANCE_OFFSETS: tuple[int, ...] = (0, 2, 4, 6, 8, 10, 12, 15)
CUT_BOUNDARY_OFFSETS: tuple[int, ...] = (-4, -2, -1, 0, 1, 2, 4)


def _to_gray_f32(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame.astype(np.float32)
    f = frame.astype(np.float32)
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def _frame_luma_stats(gray: np.ndarray, frame_idx: int, t_s: float) -> dict[str, Any]:
    p10, p50, p99 = np.percentile(gray, [10, 50, 99])
    return {
        "frame_idx": int(frame_idx),
        "t_s": round(float(t_s), 4),
        "mean": round(float(gray.mean()), 2),
        "p10": round(float(p10), 2),
        "p50": round(float(p50), 2),
        "p99": round(float(p99), 2),
    }


def compute_interior_roi_mads(frames: Sequence[np.ndarray]) -> tuple[list[float], list[float]]:
    """Compute consecutive-frame center `50%x50%` ROI MAD and full-frame MAD across grayscale/RGB frames."""
    if len(frames) < 2:
        return [], []
    prev = _to_gray_f32(frames[0])
    h, w = prev.shape
    y0, y1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    x0, x1 = w // 4, max(w // 4 + 1, (3 * w) // 4)

    roi_mads: list[float] = []
    full_mads: list[float] = []
    for i in range(1, len(frames)):
        curr = _to_gray_f32(frames[i])
        diff = np.abs(curr - prev)
        full_mads.append(float(diff.mean()))
        roi_mads.append(float(diff[y0:y1, x0:x1].mean()))
        prev = curr
    return roi_mads, full_mads


def detect_interior_cuts(
    frames_or_roi_mads: Sequence[np.ndarray] | Sequence[float],
    full_mads: Sequence[float] | None = None,
    *,
    native_fps: float = 30.0,
    start_s: float = 0.0,
    existing_cuts_f: Sequence[int] | None = None,
    min_shot_frames: int = 3,
    roi_abs_threshold: float = 12.0,
    roi_rel_multiplier: float = 3.0,
    full_abs_threshold: float = 14.0,
) -> list[dict[str, Any]]:
    """Detect native-FPS cuts including `>=3f` rapid flash cuts hidden under constant CRT/vignette borders.

    Accepts either a sequence of frames (`np.ndarray`) or precomputed `roi_mads` (with optional `full_mads`).
    """
    if not frames_or_roi_mads:
        return []

    first = frames_or_roi_mads[0]
    if isinstance(first, np.ndarray) and first.ndim >= 2:
        frame_list = [f for f in frames_or_roi_mads if isinstance(f, np.ndarray)]
        roi_seq, full_seq = compute_interior_roi_mads(frame_list)
        n_frames = len(frame_list)
    else:
        roi_seq = [float(x) for x in frames_or_roi_mads if not isinstance(x, np.ndarray)]
        full_seq = [float(x) for x in full_mads] if full_mads is not None else list(roi_seq)
        n_frames = len(roi_seq) + 1

    eff_fps = native_fps if native_fps > 0 else 30.0
    n_pairs = len(roi_seq)
    if n_pairs < 2:
        return []

    roi_arr = np.asarray(roi_seq, dtype=np.float32)
    full_arr = np.asarray(full_seq[:n_pairs], dtype=np.float32)
    min_gap = max(1, int(min_shot_frames))

    raw_candidates: list[tuple[int, float, float, float, str]] = []
    for k in range(n_pairs):
        cut_f = k + 1
        if cut_f < min_gap or cut_f > n_frames - min_gap:
            continue

        # Local peak check over immediate neighbors
        r_val = float(roi_arr[k])
        f_val = float(full_arr[k])
        prev_r = float(roi_arr[k - 1]) if k > 0 else -1.0
        next_r = float(roi_arr[k + 1]) if k + 1 < n_pairs else -1.0
        prev_f = float(full_arr[k - 1]) if k > 0 else -1.0
        next_f = float(full_arr[k + 1]) if k + 1 < n_pairs else -1.0
        is_roi_peak = (r_val >= prev_r) and (r_val > next_r or k == n_pairs - 1)
        is_full_peak = (f_val >= prev_f) and (f_val > next_f or k == n_pairs - 1)
        if not (is_roi_peak or is_full_peak):
            continue

        # Rolling local baseline excluding `[k-1, k, k+1]` so rapid flash pairs don't inflate baseline
        lo = max(0, k - 8)
        hi = min(n_pairs, k + 9)
        nb_idx = [j for j in range(lo, hi) if abs(j - k) >= 2]
        local_med_roi = float(np.median(roi_arr[nb_idx])) if nb_idx else 0.0
        local_med_full = float(np.median(full_arr[nb_idx])) if nb_idx else 0.0

        roi_trigger = is_roi_peak and (r_val >= max(roi_abs_threshold, local_med_roi * roi_rel_multiplier + 2.5))
        full_trigger = is_full_peak and (f_val >= max(full_abs_threshold, local_med_full * roi_rel_multiplier + 2.5))

        if roi_trigger or full_trigger:
            if roi_trigger and full_trigger:
                src = "full_and_roi"
            elif roi_trigger:
                src = "interior_roi"
            else:
                src = "full_frame"
            score = max(r_val, f_val)
            raw_candidates.append((cut_f, score, r_val, f_val, src))

    # Non-maximum suppression enforcing `min_shot_frames` spacing
    selected: dict[int, tuple[float, float, str]] = {}
    for cut_f, _score, r_val, f_val, src in sorted(raw_candidates, key=lambda item: -item[1]):
        if any(abs(cut_f - existing) < min_gap for existing in selected):
            continue
        selected[cut_f] = (r_val, f_val, src)

    # Merge caller-provided cut frames (preserving provided cuts and adding newly caught interior-ROI cuts)
    merged: dict[int, tuple[float, float, str]] = {}
    if existing_cuts_f:
        for cf in sorted({int(c) for c in existing_cuts_f}):
            if min_gap <= cf <= n_frames - min_gap:
                pair_i = max(0, min(n_pairs - 1, cf - 1))
                merged[cf] = (float(roi_arr[pair_i]), float(full_arr[pair_i]), "provided")
        for cf, vals in selected.items():
            if not any(abs(cf - ex) < min_gap for ex in merged):
                merged[cf] = vals
    else:
        merged = selected

    cuts: list[dict[str, Any]] = []
    for idx, cut_f in enumerate(sorted(merged.keys()), start=1):
        r_val, f_val, src = merged[cut_f]
        cuts.append(
            {
                "cut_index": idx,
                "frame_idx": int(cut_f),
                "t_s": round(start_s + cut_f / eff_fps, 4),
                "roi_mad": round(r_val, 2),
                "full_mad": round(f_val, 2),
                "source": src,
            }
        )
    return cuts


def measure_dof_edge_center_ratio(frame: np.ndarray) -> dict[str, float]:
    """Measure outer-ring vs center-ROI Laplacian variance ratio (`<1.0` indicates shallow DoF / soft edges)."""
    gray = _to_gray_f32(frame)
    h, w = gray.shape
    if h < 16 or w < 16:
        return {
            "dof_edge_over_center_ratio": 1.0,
            "dof_center_lap_var": 0.0,
            "dof_edge_lap_var": 0.0,
        }

    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    lh, lw = lap.shape

    # Exclude narrow 3% container bezel to prevent black pillarbox edges from distorting DoF
    my = min(lh // 12, max(1, int(lh * 0.03)))
    mx = min(lw // 12, max(1, int(lw * 0.03)))
    cy0, cy1 = int(lh * 0.30), max(int(lh * 0.30) + 2, int(lh * 0.70))
    cx0, cx1 = int(lw * 0.30), max(int(lw * 0.30) + 2, int(lw * 0.70))
    oy0, oy1 = int(lh * 0.20), max(int(lh * 0.20) + 2, int(lh * 0.80))
    ox0, ox1 = int(lw * 0.20), max(int(lw * 0.20) + 2, int(lw * 0.80))

    center_patch = lap[cy0:cy1, cx0:cx1]
    ring_mask = np.zeros((lh, lw), dtype=bool)
    ring_mask[my : lh - my, mx : lw - mx] = True
    ring_mask[oy0:oy1, ox0:ox1] = False

    center_var = float(np.var(center_patch))
    edge_vals = lap[ring_mask]
    edge_var = float(np.var(edge_vals)) if edge_vals.size > 0 else center_var
    ratio = edge_var / max(center_var, 1e-4)
    return {
        "dof_edge_over_center_ratio": round(min(100.0, ratio), 4),
        "dof_center_lap_var": round(center_var, 2),
        "dof_edge_lap_var": round(edge_var, 2),
    }


def measure_scanline_fft(
    frame: np.ndarray,
    *,
    min_pitch_px: float = 2.0,
    max_pitch_px: float = 16.0,
) -> dict[str, Any]:
    """Detect periodic horizontal CRT scanlines via 1D vertical luminance FFT (`pitch_px` & `mod_pct`)."""
    gray = _to_gray_f32(frame)
    h, w = gray.shape
    if h < 32 or w < 16:
        return {
            "scanline_detected": False,
            "scanline_pitch_px": None,
            "scanline_mod_pct": 0.0,
            "scanline_peak_snr": 0.0,
            "dominant_vertical_pitch_px": None,
            "dominant_vertical_mod_pct": 0.0,
        }

    # Middle 50% width & middle 80% height avoids outer bezel and subtitle overlays
    y0, y1 = int(h * 0.10), int(h * 0.90)
    x0, x1 = int(w * 0.25), int(w * 0.75)
    roi = gray[y0:y1, x0:x1]
    profile = roi.mean(axis=1).astype(np.float64)
    n = len(profile)
    mean_luma = float(profile.mean())

    # Local moving-average high-pass detrend removes slow lighting gradients without touching 2..16px scanlines
    win_len = min(n // 2 * 2 - 1, max(9, round(max_pitch_px * 2.0) | 1))
    if win_len >= 5 and n > win_len:
        pad = win_len // 2
        padded = np.pad(profile, pad, mode="edge")
        kernel = np.ones(win_len, dtype=np.float64) / float(win_len)
        trend = np.convolve(padded, kernel, mode="valid")
        detrended = profile - trend[:n]
    else:
        detrended = profile - mean_luma

    hann = np.hanning(n)
    spec = np.abs(np.fft.rfft(detrended * hann))
    power = spec * spec

    k_lo = max(2, math.ceil(n / max(max_pitch_px, 2.0)))
    k_hi = min(len(spec) - 1, math.floor(n / max(min_pitch_px, 2.0)))
    if k_hi <= k_lo:
        return {
            "scanline_detected": False,
            "scanline_pitch_px": None,
            "scanline_mod_pct": 0.0,
            "scanline_peak_snr": 0.0,
            "dominant_vertical_pitch_px": None,
            "dominant_vertical_mod_pct": 0.0,
        }

    band_power = power[k_lo : k_hi + 1]
    peak_offset = int(np.argmax(band_power))
    k_peak = k_lo + peak_offset
    peak_p = float(band_power[peak_offset])
    med_p = float(np.median(band_power))
    peak_snr = peak_p / max(med_p, 1e-9)

    w_sum = max(float(hann.sum()), 1.0)
    is_nyquist = (n % 2 == 0) and (k_peak == n // 2)
    amp = (float(spec[k_peak]) / w_sum) if is_nyquist else (2.0 * float(spec[k_peak]) / w_sum)
    peak_to_peak = 2.0 * amp
    mod_pct = min(200.0, (peak_to_peak / max(mean_luma, 1.0)) * 100.0)
    pitch_px = float(n) / float(k_peak)

    detected = bool(peak_snr >= 8.0 and mod_pct >= 1.5)
    return {
        "scanline_detected": detected,
        "scanline_pitch_px": round(pitch_px, 2) if detected else None,
        "scanline_mod_pct": round(mod_pct, 2) if detected else 0.0,
        "scanline_peak_snr": round(peak_snr, 2),
        "dominant_vertical_pitch_px": round(pitch_px, 2),
        "dominant_vertical_mod_pct": round(mod_pct, 2),
    }


def measure_flat_grain_std(frame: np.ndarray, *, subtitle_strip_ratio: float = 0.14) -> float:
    """Measure median 8x8 luma std inside low-gradient interior blocks (static film grain / matte noise)."""
    gray = _to_gray_f32(frame)
    h_full, w = gray.shape
    h = max(16, round(h_full * (1.0 - max(0.0, min(0.35, subtitle_strip_ratio)))))
    my = min(h // 10, max(2, int(h * 0.04)))
    mx = min(w // 10, max(2, int(w * 0.04)))
    roi = gray[my : h - my, mx : w - mx] if (h - 2 * my >= 16 and w - 2 * mx >= 16) else gray[:h, :]

    rh, rw = roi.shape
    bh = (rh // 8) * 8
    bw = (rw // 8) * 8
    if bh < 8 or bw < 8:
        return round(float(roi.std()), 3)

    cropped = roi[:bh, :bw]
    gx = np.abs(np.diff(cropped, axis=1, prepend=cropped[:, :1]))
    gy = np.abs(np.diff(cropped, axis=0, prepend=cropped[:1, :]))
    grad = gx + gy

    blocks_g = cropped.reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    blocks_grad = grad.reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64).mean(axis=1)
    flat_thresh = max(6.0, float(np.percentile(blocks_grad, 45)))
    flat_blocks = blocks_g[blocks_grad <= flat_thresh]
    if len(flat_blocks) == 0:
        flat_blocks = blocks_g
    return round(float(np.median(flat_blocks.std(axis=1))), 3)


def measure_temporal_bg_shimmer_mad(
    frame_prev: np.ndarray,
    frame_curr: np.ndarray,
    *,
    subtitle_strip_ratio: float = 0.14,
) -> float:
    """Measure BC-58 consecutive-frame MAD restricted to low-gradient background pixels."""
    p = _to_gray_f32(frame_prev)
    c = _to_gray_f32(frame_curr)
    h_full = p.shape[0]
    h = max(16, round(h_full * (1.0 - max(0.0, min(0.35, subtitle_strip_ratio)))))
    p_roi = p[:h, :]
    c_roi = c[:h, :]

    gx = np.abs(np.diff(p_roi, axis=1, prepend=p_roi[:, :1]))
    gy = np.abs(np.diff(p_roi, axis=0, prepend=p_roi[:1, :]))
    grad = gx + gy
    bg_thresh = max(8.0, float(np.percentile(grad, 50)))
    bg_mask = grad <= bg_thresh
    diff = np.abs(c_roi - p_roi)
    vals = diff[bg_mask]
    return round(float(vals.mean()) if vals.size > 0 else float(diff.mean()), 3)


def measure_post_cut_2f_mad(
    post_cut_frames: Sequence[np.ndarray],
    *,
    subtitle_strip_ratio: float = 0.14,
) -> float | None:
    """Measure BC-64 mean consecutive MAD over the first 2 transitions (`f0->f1`, `f1->f2`) after a cut."""
    if len(post_cut_frames) < 2:
        return None
    grays = [_to_gray_f32(f) for f in post_cut_frames[:3]]
    h_full = grays[0].shape[0]
    h = max(16, round(h_full * (1.0 - max(0.0, min(0.35, subtitle_strip_ratio)))))
    mads = [float(np.abs(grays[i][:h, :] - grays[i - 1][:h, :]).mean()) for i in range(1, len(grays))]
    return round(float(np.mean(mads)), 3)


def _apply_gamma_boost(frame_rgb: np.ndarray, gamma: float = 2.6) -> np.ndarray:
    """Lift dark footage by `gamma` (e.g. 2.6x) so low-luma textures and borders become inspectable."""
    inv_gamma = 1.0 / max(0.1, float(gamma))
    lut = np.clip(np.round(((np.arange(256, dtype=np.float32) / 255.0) ** inv_gamma) * 255.0), 0, 255).astype(np.uint8)
    return lut[frame_rgb.astype(np.uint8)]


def _to_rgb_pil(frame: np.ndarray, target_size: tuple[int, int]) -> Image.Image:
    if frame.ndim == 2:
        rgb = np.stack([frame, frame, frame], axis=-1).astype(np.uint8)
    else:
        rgb = frame.astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize(target_size, Image.Resampling.LANCZOS)


def render_entrance_ruler_strip(
    frames_with_meta: Sequence[tuple[int, int, float, np.ndarray]],
    out_path: Path,
    *,
    shot_label: str,
    font_path: Path | None = None,
    cell_w: int = 420,
) -> Path:
    """Render 0..15f entrance window strip (`[0,2,4,6,8,10,12,15]`) with cyan 1/4-grid & horizontal rulers (R1/R2)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_with_meta:
        img = Image.new("RGB", (640, 180), "#0f172a")
        img.save(out_path, quality=92)
        return out_path

    src_h, src_w = frames_with_meta[0][3].shape[:2]
    cell_h = max(120, min(320, round(cell_w * (src_h / max(1, src_w)))))
    cols = min(4, len(frames_with_meta))
    rows = (len(frames_with_meta) + cols - 1) // cols
    pad = 12
    header_h = 46
    label_h = 24

    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + label_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#0b1120")
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(font_path, 17)
    font_small = load_font(font_path, 12)
    font_tiny = load_font(font_path, 10)

    draw.text(
        (pad, 12),
        f"Entrance Strip · {shot_label} · 0..15f Native FPS (Cyan 1/4-Grid & Horizontal Rulers R1/R2)",
        fill="#f8fafc",
        font=font_title,
    )

    cyan = (0, 229, 255)
    cyan_soft = (0, 184, 212)

    for idx, (offset_f, abs_f, t_s, frame) in enumerate(frames_with_meta):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + label_h + pad)

        cell_img = _to_rgb_pil(frame, (cell_w, cell_h))
        canvas.paste(cell_img, (x0, y0))

        # Cyan 1/4-grid vertical lines (25%, 50%, 75%)
        for frac in (0.25, 0.50, 0.75):
            gx = x0 + round(cell_w * frac)
            draw.line([(gx, y0), (gx, y0 + cell_h - 1)], fill=cyan, width=1)

        # Fixed horizontal ruler lines (10%, 25%, 50%, 75%, 90%) + tick marks on left edge
        for frac in (0.10, 0.25, 0.50, 0.75, 0.90):
            gy = y0 + round(cell_h * frac)
            line_col = cyan if frac in (0.25, 0.50, 0.75) else cyan_soft
            draw.line([(x0, gy), (x0 + cell_w - 1, gy)], fill=line_col, width=1)
            draw.line([(x0, gy), (x0 + 10, gy)], fill=cyan, width=2)
            draw.text((x0 + 12, max(y0 + 2, gy - 11)), f"{int(frac * 100)}%", fill=cyan, font=font_tiny)

        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline="#334155", width=1)

        luma = float(_to_gray_f32(frame).mean())
        caption = f"+{offset_f}f | f{abs_f} | {t_s:.2f}s | Y={luma:.1f}"
        draw.rectangle([x0, y0 + cell_h, x0 + cell_w - 1, y0 + cell_h + label_h], fill="#1e293b")
        draw.text((x0 + 6, y0 + cell_h + 5), caption, fill="#e2e8f0", font=font_small)

    canvas.save(out_path, quality=94, subsampling=0)
    return out_path


def render_cut_boundary_strip(
    frames_with_meta: Sequence[tuple[int, int, float, np.ndarray]],
    out_path: Path,
    *,
    cut_label: str,
    cut_frame: int,
    pre_luma: float,
    post_luma: float,
    font_path: Path | None = None,
    cell_w: int = 256,
) -> Path:
    """Render `±4f` cut boundary strip (`[-4,-2,-1,0,+1,+2,+4]`) with frame numbers & pre/post luma (R4)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_with_meta:
        img = Image.new("RGB", (640, 180), "#0f172a")
        img.save(out_path, quality=92)
        return out_path

    src_h, src_w = frames_with_meta[0][3].shape[:2]
    cell_h = max(100, min(220, round(cell_w * (src_h / max(1, src_w)))))
    pad = 10
    cut_gap = 14
    header_h = 46
    label_h = 34

    n_cells = len(frames_with_meta)
    canvas_w = pad + n_cells * (cell_w + pad) + cut_gap
    canvas_h = header_h + pad + cell_h + label_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#0b1120")
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(font_path, 16)
    font_small = load_font(font_path, 12)

    delta_y = post_luma - pre_luma
    draw.text(
        (pad, 12),
        f"Cut Boundary {cut_label} @ f{cut_frame} | pre Y={pre_luma:.1f} -> post Y={post_luma:.1f} (ΔY={delta_y:+.1f})",
        fill="#f8fafc",
        font=font_title,
    )

    x_cursor = pad
    divider_drawn = False
    for rel_f, abs_f, t_s, frame in frames_with_meta:
        if rel_f >= 0 and not divider_drawn:
            div_x = x_cursor + cut_gap // 2 - 2
            draw.line([(div_x, header_h + 4), (div_x, canvas_h - 6)], fill="#f43f5e", width=4)
            x_cursor += cut_gap
            divider_drawn = True

        y0 = header_h + pad
        cell_img = _to_rgb_pil(frame, (cell_w, cell_h))
        canvas.paste(cell_img, (x_cursor, y0))
        outline = "#f59e0b" if rel_f == 0 else ("#38bdf8" if rel_f > 0 else "#475569")
        draw.rectangle([x_cursor, y0, x_cursor + cell_w - 1, y0 + cell_h - 1], outline=outline, width=2 if rel_f == 0 else 1)

        luma = float(_to_gray_f32(frame).mean())
        sign = "+" if rel_f >= 0 else ""
        draw.rectangle([x_cursor, y0 + cell_h, x_cursor + cell_w - 1, y0 + cell_h + label_h], fill="#1e293b")
        draw.text((x_cursor + 6, y0 + cell_h + 3), f"{sign}{rel_f}f (f{abs_f}) · {t_s:.2f}s", fill="#f8fafc", font=font_small)
        draw.text((x_cursor + 6, y0 + cell_h + 18), f"Y_mean={luma:.1f}", fill="#94a3b8", font=font_small)
        x_cursor += cell_w + pad

    canvas.save(out_path, quality=94, subsampling=0)
    return out_path


def render_steady_triplet_strip(
    frames_with_meta: Sequence[tuple[str, int, float, np.ndarray]],
    out_path: Path,
    *,
    shot_label: str,
    shot_mean_luma: float,
    gamma_boost_threshold: float = 50.0,
    gamma_value: float = 2.6,
    font_path: Path | None = None,
    cell_w: int = 440,
) -> tuple[Path, bool]:
    """Render 20%/50%/80% steady interior triplet (+ 2.6x gamma-boosted dark crop when luma < 50)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_with_meta:
        img = Image.new("RGB", (640, 180), "#0f172a")
        img.save(out_path, quality=92)
        return out_path, False

    src_h, src_w = frames_with_meta[0][3].shape[:2]
    cell_h = max(140, min(320, round(cell_w * (src_h / max(1, src_w)))))
    include_gamma = shot_mean_luma < gamma_boost_threshold
    n_panels = len(frames_with_meta) + (1 if include_gamma else 0)

    pad = 12
    header_h = 46
    label_h = 28
    canvas_w = pad + n_panels * (cell_w + pad)
    canvas_h = header_h + pad + cell_h + label_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#0b1120")
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(font_path, 16)
    font_small = load_font(font_path, 12)

    gamma_note = f" + {gamma_value:.1f}x Gamma Dark Crop" if include_gamma else ""
    draw.text(
        (pad, 12),
        f"Steady Triplet · {shot_label} · 20% / 50% / 80% (shot Y={shot_mean_luma:.1f}){gamma_note}",
        fill="#f8fafc",
        font=font_title,
    )

    y0 = header_h + pad
    for idx, (tag, abs_f, t_s, frame) in enumerate(frames_with_meta):
        x0 = pad + idx * (cell_w + pad)
        cell_img = _to_rgb_pil(frame, (cell_w, cell_h))
        canvas.paste(cell_img, (x0, y0))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline="#334155", width=1)
        luma = float(_to_gray_f32(frame).mean())
        draw.rectangle([x0, y0 + cell_h, x0 + cell_w - 1, y0 + cell_h + label_h], fill="#1e293b")
        draw.text((x0 + 8, y0 + cell_h + 7), f"{tag} | f{abs_f} | {t_s:.2f}s | Y={luma:.1f}", fill="#e2e8f0", font=font_small)

    if include_gamma:
        mid_frame = frames_with_meta[len(frames_with_meta) // 2][3]
        if mid_frame.ndim == 2:
            mid_rgb = np.stack([mid_frame, mid_frame, mid_frame], axis=-1).astype(np.uint8)
        else:
            mid_rgb = mid_frame.astype(np.uint8)
        mh, mw = mid_rgb.shape[:2]
        cy0, cy1 = int(mh * 0.175), max(int(mh * 0.175) + 4, int(mh * 0.825))
        cx0, cx1 = int(mw * 0.175), max(int(mw * 0.175) + 4, int(mw * 0.825))
        boosted = _apply_gamma_boost(mid_rgb[cy0:cy1, cx0:cx1], gamma=gamma_value)
        gx0 = pad + len(frames_with_meta) * (cell_w + pad)
        canvas.paste(_to_rgb_pil(boosted, (cell_w, cell_h)), (gx0, y0))
        draw.rectangle([gx0, y0, gx0 + cell_w - 1, y0 + cell_h - 1], outline="#f59e0b", width=2)
        draw.rectangle([gx0, y0 + cell_h, gx0 + cell_w - 1, y0 + cell_h + label_h], fill="#451a03")
        draw.text(
            (gx0 + 8, y0 + cell_h + 7),
            f"GAMMA {gamma_value:.1f}x DARK CROP (Y={shot_mean_luma:.1f}<{gamma_boost_threshold:.0f})",
            fill="#fde68a",
            font=font_small,
        )

    canvas.save(out_path, quality=94, subsampling=0)
    return out_path, include_gamma


def _parse_input_shots(
    shots: list[dict[str, Any]] | str | Path | None,
    *,
    win_start: float,
    win_end: float,
    native_fps: float,
    n_frames: int,
) -> list[tuple[int, int, str]]:
    """Normalize optional external shot boundaries into `(start_f, end_f, shot_id)` within window."""
    if shots is None:
        return []
    raw_list: list[dict[str, Any]]
    file_fps = native_fps
    if isinstance(shots, (str, Path)):
        raw = json.loads(Path(shots).expanduser().resolve().read_text(encoding="utf-8"))
        src_fps = (raw.get("source") or {}).get("fps") if isinstance(raw.get("source"), dict) else None
        file_fps = float(raw.get("fps") or src_fps or native_fps or 30.0)
        raw_list = [s for s in (raw.get("shots") or []) if isinstance(s, dict)]
    else:
        raw_list = [s for s in shots if isinstance(s, dict)]

    spans: list[tuple[int, int, str]] = []
    for idx, sh in enumerate(raw_list, start=1):
        if "startFrame" in sh and "endFrame" in sh:
            s_s = float(sh["startFrame"]) / file_fps
            e_s = float(sh["endFrame"]) / file_fps
        else:
            raw_s = sh.get("start_s")
            raw_e = sh.get("end_s")
            s_s = float(raw_s if raw_s is not None else (sh.get("start") or 0.0))
            e_s = float(raw_e if raw_e is not None else (sh.get("end") or 0.0))
        if e_s <= win_start or s_s >= win_end:
            continue
        f0 = max(0, min(n_frames - 1, round((max(win_start, s_s) - win_start) * native_fps)))
        f1 = max(f0 + 1, min(n_frames, round((min(win_end, e_s) - win_start) * native_fps)))
        sid = str(sh.get("shot") or sh.get("shot_id") or sh.get("id") or f"shot_{idx:02d}")
        spans.append((f0, f1, sid))
    spans.sort(key=lambda item: item[0])
    return spans


def _build_ffmpeg_decode_prefix(
    video_path: Path,
    ffmpeg_bin: str,
    *,
    win_start: float,
    win_dur: float | None,
) -> list[str]:
    cmd = [ffmpeg_bin, "-v", "error"]
    if win_start > 0.0:
        cmd.extend(["-ss", f"{win_start:.6f}"])
    cmd.extend(["-i", str(video_path)])
    if win_dur is not None and win_dur > 0.0:
        cmd.extend(["-t", f"{win_dur:.6f}"])
    cmd.extend(["-fps_mode", "passthrough"])
    return cmd


def _scan_window_pass1(
    video_path: Path,
    ffmpeg_bin: str,
    *,
    src_w: int,
    src_h: int,
    native_fps: float,
    win_start: float,
    win_dur: float | None,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    """O(1)-RAM native-FPS streaming scan computing luma envelope, center 50%x50% ROI MAD, and full MAD."""
    scan_w = min(480, max(64, src_w - (src_w % 2)))
    scan_h = max(36, round(scan_w * (src_h / max(1, src_w))))
    scan_h = scan_h - (scan_h % 2)
    frame_bytes = scan_w * scan_h

    cmd = _build_ffmpeg_decode_prefix(video_path, ffmpeg_bin, win_start=win_start, win_dur=win_dur)
    cmd.extend(["-vf", f"scale={scan_w}:{scan_h}:flags=area,format=gray", "-f", "rawvideo", "-"])

    y0, y1 = scan_h // 4, max(scan_h // 4 + 1, (3 * scan_h) // 4)
    x0, x1 = scan_w // 4, max(scan_w // 4 + 1, (3 * scan_w) // 4)

    envelope: list[dict[str, Any]] = []
    roi_mads: list[float] = []
    full_mads: list[float] = []
    prev: np.ndarray | None = None
    idx = 0

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            curr = np.frombuffer(buf, dtype=np.uint8).reshape(scan_h, scan_w).astype(np.float32)
            t_s = win_start + idx / native_fps
            envelope.append(_frame_luma_stats(curr, idx, t_s))
            if prev is not None:
                diff = np.abs(curr - prev)
                full_mads.append(float(diff.mean()))
                roi_mads.append(float(diff[y0:y1, x0:x1].mean()))
            prev = curr
            idx += 1
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait()

    return envelope, roi_mads, full_mads


def render_evidence_pack_markdown(pack: dict[str, Any]) -> str:
    """Render concise Markdown summary of the native-FPS Evidence Pack (`〔工具测量〕`)."""
    probe = pack["video_probe"]
    win = pack["window"]
    cadence = pack["duplicate_cadence"]
    shots = pack["shots"]
    cuts = pack["cuts"]

    lines: list[str] = [
        f"# Native-FPS Evidence Pack · `{probe['filename']}`",
        "",
        "> 本报告全部指标与帧图均为 `〔工具测量〕` 原生帧率实测证据，供多模态复核与工艺对齐使用。",
        "",
        "## 一、片源帧率与窗口概览 `〔工具测量〕`",
        "",
        f"- 分辨率：`{probe['width']}x{probe['height']}` | 原生 `r_frame_rate`：`{probe['r_frame_rate_fps']}fps` | `avg_frame_rate`：`{probe['avg_frame_rate_fps']}fps` | VFR 差值：`{probe['fps_vfr_delta']}fps`",
        f"- 扫描窗口：`{win['start_s']:.3f}s – {win['end_s']:.3f}s`（共 `{win['frames_decoded']}` 原生帧） | 检出切点：`{len(cuts)}` 处 | 镜头段：`{len(shots)}` 镜",
        f"- 重复帧周期检测：重复占比 `{cadence['duplicate_ratio'] * 100:.1f}%`（`pulldown_suspected={cadence['pulldown_suspected']}`）",
    ]
    if pack.get("pulldown_warning"):
        lines.append(f"- **帧率转换提醒**：{pack['pulldown_warning']}")
    if probe.get("vfr_or_rate_mismatch"):
        lines.append("- **VFR/帧率差异提醒**：容器 `r_frame_rate` 与 `avg_frame_rate` 存在差异，已锁定原生帧序列解码。")

    lines.extend(
        [
            "",
            "## 二、逐镜光学遥测与证据图索引 `〔工具测量〕`",
            "",
            "| 镜头 | 帧区间 & 时长 | Luma均值 | DoF边/中比 | 扫描线 Pitch/Mod | 静态颗粒 | 背景闪烁(BC-58) | 切后2f MAD(BC-64) | 证据图 |",
            "| :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for sh in shots:
        opt = sh["optical_telemetry"]
        sl_txt = (
            f"{opt['scanline_pitch_px']}px / {opt['scanline_mod_pct']}%"
            if opt.get("scanline_detected")
            else "-"
        )
        pc2 = f"{opt['post_cut_2f_mad']:.2f}" if opt.get("post_cut_2f_mad") is not None else "-"
        art = sh.get("artifacts") or {}
        links = [
            f"`{Path(art[k]).name}`"
            for k in ("entrance_strip", "steady_triplet")
            if art.get(k)
        ]
        lines.append(
            f"| `{sh['shot_id']}` | `f{sh['start_f']}–f{sh['end_f']}` ({sh['duration_s']:.2f}s) | "
            f"{sh['mean_luma']:.1f} | {opt['dof_edge_over_center_ratio']:.2f} | {sl_txt} | "
            f"{opt['flat_grain_std']:.2f} | {opt['temporal_bg_shimmer_mad']:.2f} | {pc2} | "
            f"{', '.join(links) or '-'} |"
        )

    if cuts:
        lines.extend(
            [
                "",
                "## 三、切点边界与内部 ROI 精修明细 `〔工具测量〕`",
                "",
                "| Cut | 帧号 | 时间 | 内部50% ROI MAD | 全画 MAD | 来源 | 边界帧条 |",
                "| :---: | ---: | ---: | ---: | ---: | :---: | :--- |",
            ]
        )
        for c in cuts:
            strip_ref = f"`{Path(c['cut_strip']).name}`" if c.get("cut_strip") else "-"
            lines.append(
                f"| `cut_{c['cut_index']:02d}` | `f{c['frame_idx']}` | {c['t_s']:.3f}s | "
                f"{c['roi_mad']:.2f} | {c['full_mad']:.2f} | `{c['source']}` | {strip_ref} |"
            )

    lines.append("")
    return "\n".join(lines)


def build_evidence_pack(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    shots: list[dict[str, Any]] | str | Path | None = None,
    refine_cuts: bool = True,
    toolchain: Toolchain | None = None,
    max_strip_shots: int = 40,
) -> dict[str, Any]:
    """Generate a native-FPS micro-deconstruction Evidence Pack (JSON + Markdown + review strips)."""
    vp = Path(video_path).expanduser().resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"Video not found: {vp}")

    od = Path(out_dir).expanduser().resolve()
    od.mkdir(parents=True, exist_ok=True)

    tc = toolchain or discover_toolchain()
    if not tc.ffmpeg or not tc.ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required on PATH for build_evidence_pack.")

    meta = probe_video(vp, tc.ffprobe)
    native_fps = float(meta["fps"] or 30.0)
    if native_fps <= 0.0:
        native_fps = 30.0
    duration_s = float(meta["duration"] or 0.0)
    src_w, src_h = int(meta["width"]), int(meta["height"])

    cadence = detect_duplicate_frame_cadence(vp, tc.ffmpeg, max_frames=100)
    pulldown_warning = cadence.get("pulldown_warning")

    win_start = max(0.0, float(start_s))
    win_end = min(duration_s, float(end_s)) if (end_s is not None and duration_s > 0) else (float(end_s) if end_s is not None else duration_s)
    if win_end <= win_start:
        win_end = duration_s if duration_s > win_start else win_start + 1.0
    win_dur = (win_end - win_start) if (end_s is not None or win_start > 0.0) else None

    # Pass 1: O(1)-RAM native-FPS streaming scan for luma envelope & interior-ROI cut detection
    envelope, roi_mads, full_mads = _scan_window_pass1(
        vp,
        tc.ffmpeg,
        src_w=src_w,
        src_h=src_h,
        native_fps=native_fps,
        win_start=win_start,
        win_dur=win_dur,
    )
    n_frames = len(envelope)
    if n_frames == 0:
        raise RuntimeError(f"Decoded 0 frames from {vp} in window [{win_start:.3f}, {win_end:.3f}]")

    actual_end_s = round(win_start + n_frames / native_fps, 4)

    # Resolve shots & interior-ROI cut refinement
    provided_spans = _parse_input_shots(
        shots,
        win_start=win_start,
        win_end=actual_end_s,
        native_fps=native_fps,
        n_frames=n_frames,
    )
    if provided_spans and not refine_cuts:
        shot_spans = provided_spans
        cuts_list: list[dict[str, Any]] = []
        for idx, (f0, _f1, _sid) in enumerate(shot_spans[1:], start=1):
            pi = max(0, min(len(roi_mads) - 1, f0 - 1)) if roi_mads else 0
            cuts_list.append(
                {
                    "cut_index": idx,
                    "frame_idx": int(f0),
                    "t_s": round(win_start + f0 / native_fps, 4),
                    "roi_mad": round(roi_mads[pi], 2) if roi_mads else 0.0,
                    "full_mad": round(full_mads[pi], 2) if full_mads else 0.0,
                    "source": "provided",
                }
            )
    else:
        existing_cuts = [sp[0] for sp in provided_spans if sp[0] > 0] if provided_spans else None
        cuts_list = detect_interior_cuts(
            roi_mads,
            full_mads,
            native_fps=native_fps,
            start_s=win_start,
            existing_cuts_f=existing_cuts,
            min_shot_frames=3,
        )
        boundaries = [0, *[c["frame_idx"] for c in cuts_list], n_frames]
        shot_spans = []
        for idx in range(len(boundaries) - 1):
            a, b = boundaries[idx], boundaries[idx + 1]
            if b > a:
                shot_spans.append((a, b, f"shot_{idx + 1:02d}"))

    # Plan exact frames needed at full native resolution for optical metrics & strip rendering
    needed_strip_frames: set[int] = set()
    needed_native_optical: set[int] = set()

    shot_plans: list[dict[str, Any]] = []
    for idx, (f0, f1, sid) in enumerate(shot_spans, start=1):
        length = max(1, f1 - f0)
        f20 = min(f1 - 1, f0 + math.floor(length * 0.20))
        f50 = min(f1 - 1, f0 + math.floor(length * 0.50))
        f80 = min(f1 - 1, f0 + math.floor(length * 0.80))

        shimmer_prev = max(f0, f50 - 1) if f50 > f0 else f50
        shimmer_curr = min(f1 - 1, shimmer_prev + 1) if length >= 2 else f50
        post_cut_fs = [min(f1 - 1, f0 + k) for k in range(min(3, length))]

        needed_native_optical.update({f50, shimmer_prev, shimmer_curr, *post_cut_fs})

        render_strips = idx <= max_strip_shots
        ent_pairs: list[tuple[int, int]] = []
        if render_strips:
            seen_abs: set[int] = set()
            for off in ENTRANCE_OFFSETS:
                af = f0 + off
                if af < f1 and af not in seen_abs:
                    ent_pairs.append((off, af))
                    seen_abs.add(af)
                    needed_strip_frames.add(af)
            needed_strip_frames.update({f20, f50, f80})

        shot_plans.append(
            {
                "idx": idx,
                "shot_id": sid,
                "start_f": f0,
                "end_f": f1,
                "f20": f20,
                "f50": f50,
                "f80": f80,
                "shimmer_prev": shimmer_prev,
                "shimmer_curr": shimmer_curr,
                "post_cut_fs": post_cut_fs,
                "entrance_pairs": ent_pairs,
                "render_strips": render_strips,
            }
        )

    cut_plans: list[dict[str, Any]] = []
    for c_idx, cut in enumerate(cuts_list, start=1):
        cf = int(cut["frame_idx"])
        render_cut = c_idx <= max_strip_shots
        pairs: list[tuple[int, int]] = []
        if render_cut:
            for off in CUT_BOUNDARY_OFFSETS:
                af = cf + off
                if 0 <= af < n_frames:
                    pairs.append((off, af))
                    needed_strip_frames.add(af)
        cut_plans.append({"cut": cut, "pairs": pairs, "render": render_cut})

    all_needed = needed_native_optical | needed_strip_frames

    # Pass 2: Single native-resolution RGB streaming pass caching only needed frames
    # Full-res optical frames are computed immediately or stored as grayscale; strip frames stored resized for low RAM.
    optical_gray_cache: dict[int, np.ndarray] = {}
    strip_rgb_cache: dict[int, np.ndarray] = {}
    strip_w = min(640, src_w)
    strip_h = max(36, round(strip_w * (src_h / max(1, src_w))))

    if all_needed:
        rgb_bytes = src_w * src_h * 3
        cmd2 = _build_ffmpeg_decode_prefix(vp, tc.ffmpeg, win_start=win_start, win_dur=win_dur)
        cmd2.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        proc2 = subprocess.Popen(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        f_idx = 0
        max_needed = max(all_needed)
        try:
            assert proc2.stdout is not None
            while f_idx <= max_needed:
                buf = proc2.stdout.read(rgb_bytes)
                if len(buf) < rgb_bytes:
                    break
                if f_idx in all_needed:
                    rgb = np.frombuffer(buf, dtype=np.uint8).reshape(src_h, src_w, 3)
                    if f_idx in needed_native_optical:
                        optical_gray_cache[f_idx] = np.clip(np.rint(_to_gray_f32(rgb)), 0, 255).astype(np.uint8)
                    if f_idx in needed_strip_frames:
                        if src_w > strip_w:
                            im_small = Image.fromarray(rgb, mode="RGB").resize((strip_w, strip_h), Image.Resampling.BILINEAR)
                            strip_rgb_cache[f_idx] = np.asarray(im_small, dtype=np.uint8)
                        else:
                            strip_rgb_cache[f_idx] = rgb.copy()
                f_idx += 1
        finally:
            if proc2.stdout is not None:
                proc2.stdout.close()
            if proc2.stderr is not None:
                proc2.stderr.close()
            proc2.wait()

    # Compute per-shot optical telemetry & render entrance / steady triplet strips
    entrance_dir = od / "entrance_strips"
    cut_dir = od / "cut_strips"
    triplet_dir = od / "steady_triplets"

    shots_out: list[dict[str, Any]] = []
    artifact_entrance: list[str] = []
    artifact_triplets: list[str] = []
    artifact_cuts: list[str] = []

    for plan in shot_plans:
        f0, f1 = int(plan["start_f"]), int(plan["end_f"])
        s_s = round(win_start + f0 / native_fps, 4)
        e_s = round(win_start + f1 / native_fps, 4)
        dur_s = round(max(0.0, e_s - s_s), 4)
        shot_lumas = [envelope[i]["mean"] for i in range(f0, min(f1, n_frames))]
        mean_luma = round(float(np.mean(shot_lumas)), 2) if shot_lumas else 0.0

        mid_gray = optical_gray_cache.get(int(plan["f50"]))
        if mid_gray is not None:
            dof = measure_dof_edge_center_ratio(mid_gray)
            scanline = measure_scanline_fft(mid_gray)
            grain_std = measure_flat_grain_std(mid_gray)
        else:
            dof = {"dof_edge_over_center_ratio": 1.0, "dof_center_lap_var": 0.0, "dof_edge_lap_var": 0.0}
            scanline = {
                "scanline_detected": False,
                "scanline_pitch_px": None,
                "scanline_mod_pct": 0.0,
                "scanline_peak_snr": 0.0,
                "dominant_vertical_pitch_px": None,
                "dominant_vertical_mod_pct": 0.0,
            }
            grain_std = 0.0

        sp_gray = optical_gray_cache.get(int(plan["shimmer_prev"]))
        sc_gray = optical_gray_cache.get(int(plan["shimmer_curr"]))
        shimmer_mad = (
            measure_temporal_bg_shimmer_mad(sp_gray, sc_gray)
            if (sp_gray is not None and sc_gray is not None and plan["shimmer_prev"] != plan["shimmer_curr"])
            else 0.0
        )

        pc_frames = [optical_gray_cache[f] for f in plan["post_cut_fs"] if f in optical_gray_cache]
        post_cut_2f = measure_post_cut_2f_mad(pc_frames)

        shot_artifacts: dict[str, str | None] = {
            "entrance_strip": None,
            "steady_triplet": None,
        }
        gamma_boost_used = False
        if plan["render_strips"]:
            ent_items = [
                (off, af, round(win_start + af / native_fps, 4), strip_rgb_cache[af])
                for off, af in plan["entrance_pairs"]
                if af in strip_rgb_cache
            ]
            if ent_items:
                ent_path = entrance_dir / f"shot_{plan['idx']:02d}_0_15f_ruler.jpg"
                render_entrance_ruler_strip(
                    ent_items,
                    ent_path,
                    shot_label=str(plan["shot_id"]),
                    font_path=tc.chinese_font,
                )
                rel_ent = ent_path.relative_to(od).as_posix()
                shot_artifacts["entrance_strip"] = rel_ent
                artifact_entrance.append(rel_ent)

            trip_items = [
                (tag, af, round(win_start + af / native_fps, 4), strip_rgb_cache[af])
                for tag, af in (("20%", plan["f20"]), ("50%", plan["f50"]), ("80%", plan["f80"]))
                if af in strip_rgb_cache
            ]
            if trip_items:
                trip_path = triplet_dir / f"shot_{plan['idx']:02d}_20_50_80.jpg"
                _, gamma_boost_used = render_steady_triplet_strip(
                    trip_items,
                    trip_path,
                    shot_label=str(plan["shot_id"]),
                    shot_mean_luma=mean_luma,
                    font_path=tc.chinese_font,
                )
                rel_trip = trip_path.relative_to(od).as_posix()
                shot_artifacts["steady_triplet"] = rel_trip
                artifact_triplets.append(rel_trip)

        shots_out.append(
            {
                "shot_id": str(plan["shot_id"]),
                "index": int(plan["idx"]),
                "start_f": f0,
                "end_f": f1,
                "duration_f": f1 - f0,
                "start_s": s_s,
                "end_s": e_s,
                "duration_s": dur_s,
                "mean_luma": mean_luma,
                "sample_triplets_sec": compute_sample_triplets_sec(s_s, e_s),
                "sample_triplets_f": [int(plan["f20"]), int(plan["f50"]), int(plan["f80"])],
                "gamma_dark_crop_rendered": gamma_boost_used,
                "optical_telemetry": {
                    **dof,
                    **scanline,
                    "flat_grain_std": grain_std,
                    "temporal_bg_shimmer_mad": shimmer_mad,
                    "post_cut_2f_mad": post_cut_2f,
                },
                "artifacts": shot_artifacts,
            }
        )

    # Render cut boundary strips (`±4f`)
    cuts_out: list[dict[str, Any]] = []
    for c_plan in cut_plans:
        cut = dict(c_plan["cut"])
        cf = int(cut["frame_idx"])
        pre_luma = float(envelope[max(0, cf - 1)]["mean"])
        post_luma = float(envelope[min(n_frames - 1, cf)]["mean"])
        cut["pre_luma"] = round(pre_luma, 2)
        cut["post_luma"] = round(post_luma, 2)
        cut["luma_delta"] = round(post_luma - pre_luma, 2)
        cut["cut_strip"] = None

        if c_plan["render"]:
            c_items = [
                (off, af, round(win_start + af / native_fps, 4), strip_rgb_cache[af])
                for off, af in c_plan["pairs"]
                if af in strip_rgb_cache
            ]
            if c_items:
                c_path = cut_dir / f"cut_{int(cut['cut_index']):02d}_pm4f.jpg"
                render_cut_boundary_strip(
                    c_items,
                    c_path,
                    cut_label=f"cut_{int(cut['cut_index']):02d}",
                    cut_frame=cf,
                    pre_luma=pre_luma,
                    post_luma=post_luma,
                    font_path=tc.chinese_font,
                )
                rel_c = c_path.relative_to(od).as_posix()
                cut["cut_strip"] = rel_c
                artifact_cuts.append(rel_c)
        cuts_out.append(cut)

    pack: dict[str, Any] = {
        "schema_version": "evidence_pack_v1",
        "source_tag": "工具测量",
        "video_probe": {
            "filename": vp.name,
            "width": src_w,
            "height": src_h,
            "duration_s": duration_s,
            "fps": native_fps,
            "r_frame_rate_fps": float(meta["r_frame_rate_fps"]),
            "avg_frame_rate_fps": float(meta["avg_frame_rate_fps"]),
            "fps_vfr_delta": float(meta["fps_vfr_delta"]),
            "vfr_or_rate_mismatch": bool(meta["vfr_or_rate_mismatch"]),
            "v_codec": meta.get("v_codec"),
        },
        "duplicate_cadence": cadence,
        "pulldown_warning": pulldown_warning,
        "window": {
            "start_s": round(win_start, 4),
            "end_s": actual_end_s,
            "frames_decoded": n_frames,
            "native_fps": native_fps,
        },
        "frame_luma_envelope": envelope,
        "cuts": cuts_out,
        "shots": shots_out,
        "artifacts": {
            "json": "evidence_pack.json",
            "markdown": "evidence_pack.md",
            "entrance_strips": artifact_entrance,
            "cut_strips": artifact_cuts,
            "steady_triplets": artifact_triplets,
        },
    }

    (od / "evidence_pack.json").write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
    (od / "evidence_pack.md").write_text(render_evidence_pack_markdown(pack), encoding="utf-8")
    return pack
