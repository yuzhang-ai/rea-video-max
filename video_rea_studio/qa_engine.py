"""Unified production & benchmark QA engine (`rea-studio qa-check`).

Applies the exact same objective measurement ruler (`〔工具测量〕`) to both
external benchmark videos and self-produced final/gate renders:
- ffprobe stream specs (both `r_frame_rate` and `avg_frame_rate` VFR guard) & A/V delta
- ffmpeg ebur128 Integrated LUFS / True Peak / LRA (aligned with B5: -14 LUFS / <= -1.5 dBFS)
- BC-58 background temporal shimmer guard (catches animated-noise gaming on flat backgrounds)
- 2fps subtitle-excluded canvas static ratio (diagnostic-only telemetry; never a strict fail gate)
- native-FPS (or configurable rate) pure-black run & half-screen black-tile anomaly scan
- optional timeline-linked per-shot static ranking, ending pure-voice silence RMS,
  and 640x360 mobile readability contact boards.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_rea_studio.config import Toolchain, discover_toolchain

DEFAULT_QA_THRESHOLDS: dict[str, float] = {
    "av_delta_max_s": 0.05,
    "lufs_min": -15.5,
    "lufs_max": -13.0,
    "true_peak_max_dbfs": -1.5,
    "bg_shimmer_mad_max": 1.5,
    "black_frames_max": 0.0,
    "black_tiles_max": 0.0,
    # Diagnostic reference only (BC-58: never fails hard gates / --strict)
    "static_mad035_diag_ref_pct": 35.0,
    "max_static_run_diag_ref_s": 3.5,
}


@dataclass(frozen=True)
class QaOptions:
    """Runtime options for `run_video_qa`."""

    motion_fps: float = 2.0
    # 0.0 => scan at native source FPS (capped at 30 fps for speed) via rawvideo pipe
    black_fps: float = 0.0
    subtitle_strip_ratio: float = 0.15
    allow_brief_black_s: float = 0.0
    allow_dark_split: bool = False
    build_boards: bool = False
    board_cell_w: int = 640
    board_cell_h: int = 360
    board_cols: int = 3
    board_max_cells: int = 18


def _parse_fps_ratio(raw: str | None) -> float:
    text = str(raw or "0/1").strip()
    if "/" in text:
        num, den = text.split("/", 1)
        den_f = float(den)
        return round(float(num) / den_f, 3) if den_f > 0 else 0.0
    try:
        return round(float(text), 3)
    except ValueError:
        return 0.0


def parse_ebur128_output(stderr_text: str) -> dict[str, float | None]:
    """Parse final Summary Integrated LUFS, LRA, and True Peak from ffmpeg ebur128 stderr."""
    summary_idx = stderr_text.rfind("Summary:")
    scope = stderr_text[summary_idx:] if summary_idx != -1 else stderr_text
    m_i = re.findall(r"I:\s+(-?\d+(?:\.\d+)?)\s+LUFS", scope)
    m_lra = re.findall(r"LRA:\s+(\d+(?:\.\d+)?)\s+LU", scope)
    m_tp = re.findall(r"Peak:\s+(-?\d+(?:\.\d+)?)\s+dBFS", scope)
    return {
        "integrated_lufs": float(m_i[-1]) if m_i else None,
        "lra_lu": float(m_lra[-1]) if m_lra else None,
        "true_peak_dbfs": float(m_tp[-1]) if m_tp else None,
    }


def probe_av_streams(video_path: Path, ffprobe_bin: str) -> dict[str, Any]:
    """Probe exact video/audio stream specs, native r_frame_rate vs avg_frame_rate, and A/V delta."""
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    meta = json.loads(proc.stdout)
    streams = meta.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise ValueError(f"No video stream found in {video_path}")

    fmt_dur = float((meta.get("format") or {}).get("duration") or 0.0)
    v_dur = float(v_stream.get("duration") or fmt_dur)
    a_dur = float(a_stream.get("duration") or fmt_dur) if a_stream is not None else None
    av_delta = round(abs(v_dur - a_dur), 4) if a_dur is not None else None

    r_fps = _parse_fps_ratio(v_stream.get("r_frame_rate"))
    avg_fps = _parse_fps_ratio(v_stream.get("avg_frame_rate"))
    # Prefer native r_frame_rate when sensible (<= 240fps), else fallback to avg_frame_rate
    native_fps = r_fps if 0.0 < r_fps <= 240.0 else avg_fps
    fps_delta = round(abs(r_fps - avg_fps), 3) if (r_fps > 0.0 and avg_fps > 0.0) else 0.0

    return {
        "file_bytes": video_path.stat().st_size,
        "file_mib": round(video_path.stat().st_size / (1024 * 1024), 2),
        "video_codec": str(v_stream.get("codec_name") or ""),
        "pix_fmt": str(v_stream.get("pix_fmt") or ""),
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": native_fps,
        "r_frame_rate_fps": r_fps,
        "avg_frame_rate_fps": avg_fps,
        "fps_vfr_delta": fps_delta,
        "vfr_or_rate_mismatch": fps_delta > 0.05,
        "nb_frames": int(v_stream.get("nb_frames") or 0),
        "video_duration_s": round(v_dur, 4),
        "has_audio": a_stream is not None,
        "audio_codec": str(a_stream.get("codec_name") or "") if a_stream else None,
        "sample_rate": int(a_stream.get("sample_rate") or 0) if a_stream else None,
        "channels": int(a_stream.get("channels") or 0) if a_stream else None,
        "audio_bitrate": int(a_stream.get("bit_rate") or 0) if (a_stream and a_stream.get("bit_rate")) else None,
        "audio_duration_s": round(a_dur, 4) if a_dur is not None else None,
        "av_delta_s": av_delta,
        "format_duration_s": round(fmt_dur, 4),
    }


def measure_loudness(video_path: Path, ffmpeg_bin: str) -> dict[str, float | None]:
    """Measure full-file Integrated LUFS, LRA, and True Peak via ffmpeg ebur128."""
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-nostats",
            "-i",
            str(video_path),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return parse_ebur128_output(proc.stderr)


def analyze_motion_series(
    mad_values: list[float],
    motion_fps: float,
    *,
    mad_strict: float = 0.35,
    mad_loose: float = 0.50,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute diagnostic static ratios and continuous static spans from consecutive frame MAD series."""
    if not mad_values or motion_fps <= 0:
        return {
            "pairs_measured": 0,
            "static_ratio_mad_lt_035_pct": 0.0,
            "static_ratio_mad_lt_050_pct": 0.0,
            "max_static_run_s_lt_035": 0.0,
            "longest_static_span_s": None,
            "top_static_runs": [],
            "mad_median": 0.0,
            "mad_p90": 0.0,
        }

    arr = np.asarray(mad_values, dtype=np.float32)
    dt = 1.0 / motion_fps

    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for idx, val in enumerate(mad_values):
        if val < mad_strict:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None:
                runs.append((run_start, idx))
                run_start = None
    if run_start is not None:
        runs.append((run_start, len(mad_values)))

    runs_sorted = sorted(runs, key=lambda r: r[1] - r[0], reverse=True)
    top_runs = [
        {
            "start_s": round(s * dt, 2),
            "end_s": round(e * dt, 2),
            "duration_s": round((e - s) * dt, 2),
        }
        for s, e in runs_sorted[:top_k]
    ]
    longest = top_runs[0] if top_runs else None

    return {
        "pairs_measured": len(mad_values),
        "static_ratio_mad_lt_035_pct": round(float(np.mean(arr < mad_strict) * 100.0), 1),
        "static_ratio_mad_lt_050_pct": round(float(np.mean(arr < mad_loose) * 100.0), 1),
        "max_static_run_s_lt_035": longest["duration_s"] if longest else 0.0,
        "longest_static_span_s": [longest["start_s"], longest["end_s"]] if longest else None,
        "top_static_runs": top_runs,
        "mad_median": round(float(np.median(arr)), 3),
        "mad_p90": round(float(np.percentile(arr, 90)), 3),
    }


def measure_bg_temporal_shimmer(
    gray_frames: list[np.ndarray],
    *,
    flat_grad_thresh: float = 4.0,
    min_flat_ratio: float = 0.15,
    cut_mad_skip: float = 20.0,
) -> dict[str, Any]:
    """Detect BC-58 animated background grain/shimmer on low-gradient background regions.

    On real static backgrounds (including static paper grain or moving foreground cards over
    a clean backdrop), low-gradient background pixels stay stable between consecutive frames
    (`bg_shimmer_mad_median` ~ 0.0–0.4). Animated procedural noise layers jitter every flat
    pixel on every frame, pushing median flat-zone temporal diff well above 1.5.
    """
    if len(gray_frames) < 2:
        return {
            "pairs_evaluated": 0,
            "bg_shimmer_mad_median": 0.0,
            "bg_shimmer_mad_p90": 0.0,
        }

    def _spatial_grad(im: np.ndarray) -> np.ndarray:
        gx = np.abs(np.diff(im, axis=1, prepend=im[:, :1]))
        gy = np.abs(np.diff(im, axis=0, prepend=im[:1, :]))
        return gx + gy

    pair_medians: list[float] = []
    prev = gray_frames[0]
    prev_grad = _spatial_grad(prev)
    for curr in gray_frames[1:]:
        curr_grad = _spatial_grad(curr)
        diff = np.abs(curr - prev)
        if float(np.mean(diff)) < cut_mad_skip:
            flat_mask = (prev_grad < flat_grad_thresh) & (curr_grad < flat_grad_thresh)
            if float(np.mean(flat_mask)) >= min_flat_ratio:
                pair_medians.append(float(np.median(diff[flat_mask])))
        prev = curr
        prev_grad = curr_grad

    if not pair_medians:
        return {
            "pairs_evaluated": 0,
            "bg_shimmer_mad_median": 0.0,
            "bg_shimmer_mad_p90": 0.0,
        }

    arr = np.asarray(pair_medians, dtype=np.float32)
    return {
        "pairs_evaluated": len(pair_medians),
        "bg_shimmer_mad_median": round(float(np.median(arr)), 3),
        "bg_shimmer_mad_p90": round(float(np.percentile(arr, 90)), 3),
    }


def detect_black_frame_or_tile(gray: np.ndarray) -> tuple[bool, bool]:
    """Detect pure-black frame or anomalous pure-black half-canvas tile.

    Returns `(is_pure_black, has_half_black_tile)`.
    Excludes normal dark backgrounds (where the other half is also dark) and
    requires a sharp contrast between a pitch-black half (`mean < 2.0`, `p95 < 4.0`)
    and a lit opposite half (`mean > 35.0`).
    """
    h, w = gray.shape
    mean_all = float(gray.mean())
    if mean_all < 4.0 and float(np.percentile(gray, 98)) < 10.0:
        return True, False

    mid_x = w // 2
    mid_y = h // 2
    halves = [
        (gray[:, :mid_x], gray[:, mid_x:]),
        (gray[:, mid_x:], gray[:, :mid_x]),
        (gray[:mid_y, :], gray[mid_y:, :]),
        (gray[mid_y:, :], gray[:mid_y, :]),
    ]
    for dark_half, other_half in halves:
        if (
            float(dark_half.mean()) < 2.0
            and float(np.percentile(dark_half, 95)) < 4.0
            and float(other_half.mean()) > 35.0
        ):
            return False, True
    return False, False


def summarize_black_scan(
    black_flags: list[bool],
    tile_flags: list[bool],
    scan_fps: float,
    *,
    allow_brief_black_s: float = 0.0,
) -> dict[str, Any]:
    """Group consecutive pure-black detections into runs and separate brief intentional buffers."""
    dt = 1.0 / max(0.1, scan_fps)
    runs: list[dict[str, Any]] = []
    run_start: int | None = None
    for idx, flag in enumerate(black_flags):
        if flag:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            n_frames = idx - run_start
            dur_s = round(n_frames * dt, 3)
            runs.append(
                {
                    "start_s": round(run_start * dt, 3),
                    "end_s": round(idx * dt, 3),
                    "frames": n_frames,
                    "duration_s": dur_s,
                    "is_brief_buffer": bool(allow_brief_black_s > 0.0 and dur_s <= allow_brief_black_s),
                }
            )
            run_start = None
    if run_start is not None:
        n_frames = len(black_flags) - run_start
        dur_s = round(n_frames * dt, 3)
        runs.append(
            {
                "start_s": round(run_start * dt, 3),
                "end_s": round(len(black_flags) * dt, 3),
                "frames": n_frames,
                "duration_s": dur_s,
                "is_brief_buffer": bool(allow_brief_black_s > 0.0 and dur_s <= allow_brief_black_s),
            }
        )

    anomalous_black_frames = sum(r["frames"] for r in runs if not r["is_brief_buffer"])
    brief_buffer_runs = sum(1 for r in runs if r["is_brief_buffer"])
    all_black_times = [round(i * dt, 2) for i, flag in enumerate(black_flags) if flag]
    tile_times = [round(i * dt, 2) for i, flag in enumerate(tile_flags) if flag]

    return {
        "sampled_frames": len(black_flags),
        "black_fps": round(scan_fps, 3),
        "pure_black_count": anomalous_black_frames,
        "raw_pure_black_count": sum(1 for flag in black_flags if flag),
        "brief_black_buffer_runs": brief_buffer_runs,
        "allow_brief_black_s": allow_brief_black_s,
        "pure_black_runs": runs[:20],
        "pure_black_times_s": all_black_times[:20],
        "half_black_tile_count": len(tile_times),
        "half_black_tile_times_s": tile_times[:20],
    }


def _scan_frames_ffmpeg(
    video_path: Path,
    ffmpeg_bin: str,
    *,
    motion_fps: float,
    black_fps: float,
    native_fps: float,
    subtitle_strip_ratio: float,
    allow_brief_black_s: float = 0.0,
) -> tuple[dict[str, Any], list[float], dict[str, Any]]:
    """Run 2fps canvas-MAD + BC-58 shimmer scan and native-FPS rawvideo black-frame/tile scan."""
    with tempfile.TemporaryDirectory(prefix="rea_qa_") as tmp_str:
        tmp = Path(tmp_str)
        # 1. Motion & BC-58 background shimmer scan at motion_fps (320x180 grayscale)
        mot_dir = tmp / "motion"
        mot_dir.mkdir()
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"fps={motion_fps},scale=320:180",
                "-q:v",
                "4",
                str(mot_dir / "f_%05d.jpg"),
            ],
            check=True,
        )
        m_files = sorted(mot_dir.glob("f_*.jpg"))
        mads: list[float] = []
        canvas_frames: list[np.ndarray] = []
        prev: np.ndarray | None = None
        crop_h = max(16, round(180 * (1.0 - max(0.0, min(0.4, subtitle_strip_ratio)))))
        for fp in m_files:
            arr = np.asarray(Image.open(fp).convert("L"), dtype=np.float32)
            canvas = arr[:crop_h, :]
            canvas_frames.append(canvas)
            if prev is not None:
                mads.append(float(np.mean(np.abs(canvas - prev))))
            prev = canvas
        motion_summary = analyze_motion_series(mads, motion_fps)
        shimmer_summary = measure_bg_temporal_shimmer(canvas_frames)
        motion_summary.update(shimmer_summary)
        motion_summary["sampled_frames"] = len(m_files)
        motion_summary["motion_fps"] = motion_fps
        motion_summary["subtitle_strip_excluded_ratio"] = subtitle_strip_ratio

    # 2. Fast rawvideo grayscale pipe for black-frame & half-black-tile scan
    resolved_black_fps = (
        min(30.0, native_fps) if (black_fps <= 0.0 and native_fps > 0.0) else (black_fps if black_fps > 0.0 else 30.0)
    )
    w_blk, h_blk = 160, 90
    vf_blk = f"scale={w_blk}:{h_blk}" if (black_fps <= 0.0 and 0.0 < native_fps <= 30.0) else f"fps={resolved_black_fps},scale={w_blk}:{h_blk}"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            vf_blk,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    frame_bytes = w_blk * h_blk
    raw_buf = proc.stdout
    n_blk = len(raw_buf) // frame_bytes
    black_flags: list[bool] = []
    tile_flags: list[bool] = []
    if n_blk > 0:
        frames = np.frombuffer(raw_buf[: n_blk * frame_bytes], dtype=np.uint8).reshape((n_blk, h_blk, w_blk))
        for idx in range(n_blk):
            is_blk, is_tile = detect_black_frame_or_tile(frames[idx].astype(np.float32))
            black_flags.append(is_blk)
            tile_flags.append(is_tile)

    black_summary = summarize_black_scan(
        black_flags,
        tile_flags,
        resolved_black_fps,
        allow_brief_black_s=allow_brief_black_s,
    )
    return motion_summary, mads, black_summary


def compute_shot_static_breakdown(
    mad_values: list[float],
    motion_fps: float,
    timeline: dict[str, Any],
    *,
    default_fps: float = 30.0,
) -> list[dict[str, Any]]:
    """Compute per-shot diagnostic static ratio and longest dead span using timeline `shots`."""
    fps = float(timeline.get("fps") or default_fps)
    shots = list(timeline.get("shots") or [])
    if not mad_values or not shots or motion_fps <= 0:
        return []

    rows: list[dict[str, Any]] = []
    for sh in shots:
        s_sec = float(sh.get("startFrame", 0)) / fps
        e_sec = float(sh.get("endFrame", 0)) / fps
        i0 = max(0, math.floor(s_sec * motion_fps))
        i1 = min(len(mad_values), math.ceil(e_sec * motion_fps))
        sub = mad_values[i0:i1]
        if not sub:
            continue
        stats = analyze_motion_series(sub, motion_fps, top_k=1)
        rows.append(
            {
                "shot": str(sh.get("shot") or ""),
                "start_s": round(s_sec, 2),
                "end_s": round(e_sec, 2),
                "duration_s": round(e_sec - s_sec, 2),
                "static_ratio_mad_lt_035_pct": stats["static_ratio_mad_lt_035_pct"],
                "max_static_run_s_lt_035": stats["max_static_run_s_lt_035"],
                "mad_median": stats["mad_median"],
            }
        )
    return sorted(rows, key=lambda r: r["static_ratio_mad_lt_035_pct"], reverse=True)


def measure_ending_voice_gaps(
    video_path: Path,
    timeline: dict[str, Any],
    ffmpeg_bin: str,
    video_duration_s: float,
    *,
    default_fps: float = 30.0,
) -> dict[str, Any] | None:
    """Measure RMS dBFS in the ending inter-line gaps and post-outro tail."""
    lines = list(timeline.get("lines") or [])
    if len(lines) < 3:
        return None
    fps = float(timeline.get("fps") or default_fps)

    def _lstart(ln: dict[str, Any]) -> float:
        return float(ln["start"]) if "start" in ln else float(ln["startFrame"]) / fps

    def _lend(ln: dict[str, Any]) -> float:
        return float(ln["end"]) if "end" in ln else float(ln["endFrame"]) / fps

    l_a, l_b, l_c = lines[-3], lines[-2], lines[-1]
    t0 = max(0.0, _lstart(l_a) - 3.0)
    with tempfile.TemporaryDirectory(prefix="rea_qa_tail_") as tmp_str:
        tail_wav = Path(tmp_str) / "tail.wav"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-ss",
                f"{t0:.3f}",
                "-i",
                str(video_path),
                "-ar",
                "48000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tail_wav),
            ],
            check=True,
        )
        raw = tail_wav.read_bytes()[44:]
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    sr = 48000

    def _rms_db(s_abs: float, e_abs: float) -> float | None:
        if e_abs <= s_abs + 0.01:
            return None
        i0 = max(0, round((s_abs - t0) * sr))
        i1 = min(len(samples), round((e_abs - t0) * sr))
        seg = samples[i0:i1]
        if len(seg) == 0:
            return None
        rms = float(np.sqrt(np.mean(seg * seg)))
        return -140.0 if rms < 1e-7 else round(20.0 * math.log10(rms), 2)

    return {
        "window_start_s": round(t0, 3),
        "pre_drain_s": [round(max(t0, _lstart(l_a) - 1.5), 2), round(max(t0, _lstart(l_a) - 0.5), 2)],
        "pre_drain_rms_dbfs": _rms_db(max(t0, _lstart(l_a) - 1.5), max(t0, _lstart(l_a) - 0.5)),
        "gap_penultimate_rms_dbfs": _rms_db(_lend(l_a) + 0.04, _lstart(l_b) - 0.04),
        "gap_last_rms_dbfs": _rms_db(_lend(l_b) + 0.04, _lstart(l_c) - 0.04),
        "last_line_voice_rms_dbfs": _rms_db(_lstart(l_c), _lend(l_c)),
        "post_last_line_tail_rms_dbfs": _rms_db(_lend(l_c) + 0.05, max(_lend(l_c) + 0.06, video_duration_s - 0.02)),
    }


def _load_font(font_path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path and font_path.is_file():
        try:
            return ImageFont.truetype(str(font_path), size)
        except OSError:
            pass
    return ImageFont.load_default()


def build_mobile_contact_boards(
    video_path: Path,
    out_dir: Path,
    ffmpeg_bin: str,
    *,
    timeline: dict[str, Any] | None = None,
    duration_s: float = 0.0,
    default_fps: float = 30.0,
    font_path: Path | None = None,
    cell_w: int = 640,
    cell_h: int = 360,
    cols: int = 3,
    max_per_board: int = 18,
) -> list[str]:
    """Generate exact 640x360-per-cell mobile readability contact boards."""
    anchors: list[tuple[float, str]] = []
    if timeline and timeline.get("lines"):
        fps = float(timeline.get("fps") or default_fps)
        for ln in timeline["lines"]:
            s_sec = float(ln["start"]) if "start" in ln else float(ln["startFrame"]) / fps
            e_sec = float(ln["end"]) if "end" in ln else float(ln["endFrame"]) / fps
            mid = round((s_sec + e_sec) / 2.0, 3)
            label = f"L{int(ln.get('i', 0)):02d} [{ln.get('shot', '')}] {mid:06.2f}s"
            anchors.append((mid, label))
    else:
        n_samples = max(6, min(24, round(duration_s / 8.0) or 12))
        step = duration_s / max(1, n_samples)
        for idx in range(n_samples):
            ts = round(min(max(0.1, (idx + 0.5) * step), max(0.1, duration_s - 0.1)), 2)
            mm, ss = int(ts) // 60, int(ts) % 60
            anchors.append((ts, f"#{idx + 1:02d} {mm:02d}:{ss:02d} ({ts:.1f}s)"))

    boards_dir = out_dir / "qa_boards"
    boards_dir.mkdir(parents=True, exist_ok=True)
    font = _load_font(font_path, 20)
    written: list[str] = []

    with tempfile.TemporaryDirectory(prefix="rea_qa_boards_") as tmp_str:
        tmp = Path(tmp_str)
        frame_items: list[tuple[Path, str]] = []
        for idx, (ts, label) in enumerate(anchors):
            fp = tmp / f"cell_{idx:04d}.jpg"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={cell_w}:{cell_h}:force_original_aspect_ratio=decrease,pad={cell_w}:{cell_h}:(ow-iw)/2:(oh-ih)/2:color=black",
                    "-q:v",
                    "3",
                    str(fp),
                ],
                check=True,
            )
            if fp.is_file():
                frame_items.append((fp, label))

        header_h = 30
        pad = 10
        for b_idx in range(0, len(frame_items), max_per_board):
            chunk = frame_items[b_idx : b_idx + max_per_board]
            rows = math.ceil(len(chunk) / cols)
            sheet_w = cols * cell_w + (cols + 1) * pad
            sheet_h = rows * (cell_h + header_h) + (rows + 1) * pad
            canvas = Image.new("RGB", (sheet_w, sheet_h), (24, 26, 32))
            draw = ImageDraw.Draw(canvas)
            for c_idx, (fp, label) in enumerate(chunk):
                r = c_idx // cols
                c = c_idx % cols
                x0 = pad + c * (cell_w + pad)
                y0 = pad + r * (cell_h + header_h + pad)
                draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h], fill=(38, 42, 52))
                draw.text((x0 + 8, y0 + 5), label, fill=(242, 244, 248), font=font)
                with Image.open(fp) as im:
                    canvas.paste(im.convert("RGB"), (x0, y0 + header_h))
            out_img = boards_dir / f"mobile_640x360_board_{b_idx // max_per_board + 1:02d}.jpg"
            canvas.save(out_img, quality=90)
            written.append(str(out_img))
    return written


def evaluate_qa_checks(
    streams: dict[str, Any],
    loudness: dict[str, float | None],
    motion: dict[str, Any],
    black: dict[str, Any],
    thresholds: dict[str, float] | None = None,
    *,
    allow_dark_split: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate objective measurements against hard gates and diagnostic telemetry.

    Hard gates (`gate_level="hard"`) control `--strict` / `all_within_bounds`:
    - A/V duration delta, Integrated LUFS (B5), True Peak (B5), BC-58 bg shimmer, black anomalies.

    Static-ratio metrics (`gate_level="diagnostic"`) are explicitly non-blocking to eliminate
    the BC-58 noise-gaming incentive.
    """
    th = dict(DEFAULT_QA_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    checks: list[dict[str, Any]] = []

    def _add(name: str, measured: Any, bound: str, ok: bool, *, gate_level: str = "hard") -> None:
        checks.append(
            {
                "metric": name,
                "measured": measured,
                "threshold": bound,
                "within_bound": ok,
                "gate_level": gate_level,
            }
        )

    av = streams.get("av_delta_s")
    if av is not None:
        _add("av_delta_s", av, f"<= {th['av_delta_max_s']}s", float(av) <= th["av_delta_max_s"])

    lufs = loudness.get("integrated_lufs")
    if lufs is not None:
        _add(
            "integrated_lufs",
            lufs,
            f"[{th['lufs_min']}, {th['lufs_max']}] LUFS",
            th["lufs_min"] <= float(lufs) <= th["lufs_max"],
        )

    tp = loudness.get("true_peak_dbfs")
    if tp is not None:
        _add("true_peak_dbfs", tp, f"<= {th['true_peak_max_dbfs']} dBFS", float(tp) <= th["true_peak_max_dbfs"])

    if "bg_shimmer_mad_median" in motion:
        shimmer = float(motion.get("bg_shimmer_mad_median", 0.0))
        _add(
            "bg_shimmer_mad_median",
            shimmer,
            f"<= {th['bg_shimmer_mad_max']} (BC-58 guard)",
            shimmer <= th["bg_shimmer_mad_max"],
            gate_level="hard",
        )

    blk_n = int(black.get("pure_black_count", 0))
    _add("pure_black_frames", blk_n, f"<= {int(th['black_frames_max'])}", blk_n <= th["black_frames_max"])

    tile_n = int(black.get("half_black_tile_count", 0))
    _add(
        "half_black_tiles",
        tile_n,
        "diagnostic (allow_dark_split)" if allow_dark_split else f"<= {int(th['black_tiles_max'])}",
        True if allow_dark_split else tile_n <= th["black_tiles_max"],
        gate_level="diagnostic" if allow_dark_split else "hard",
    )

    # Diagnostic-only telemetry (never triggers --strict failure; prevents BC-58 static-rate gaming)
    sr035 = float(motion.get("static_ratio_mad_lt_035_pct", 0.0))
    _add(
        "static_ratio_mad_lt_035_pct",
        sr035,
        f"diagnostic only (ref <= {th['static_mad035_diag_ref_pct']}%)",
        True,
        gate_level="diagnostic",
    )

    max_run = float(motion.get("max_static_run_s_lt_035", 0.0))
    _add(
        "max_static_run_s_lt_035",
        max_run,
        f"diagnostic only (ref <= {th['max_static_run_diag_ref_s']}s)",
        True,
        gate_level="diagnostic",
    )

    return checks


def render_qa_markdown(report: dict[str, Any]) -> str:
    """Render concise PM/engineer QA audit summary Markdown with strict tool tags."""
    st = report["streams"]
    ld = report["loudness"]
    mt = report["motion"]
    bk = report["black_scan"]
    checks = report["checks"]
    exceeded = [c for c in checks if c.get("gate_level", "hard") == "hard" and not c["within_bound"]]

    lines = [
        f"# 视频质量实测报告 · `{Path(report['video_path']).name}`",
        "",
        "> 所有指标均为 `〔工具测量〕` 原始实测值，用于横向基准对照或生产门禁排查（静止率仅作诊断观测，不作硬门禁，防 BC-58 噪点刷分）。",
        "",
        "## 一、核心音画指标 `〔工具测量〕`",
        "",
        "| 指标 | 级别 | 实测值 | 参考区间 | 状态 |",
        "| :--- | :---: | :--- | :--- | :---: |",
    ]
    for c in checks:
        lvl = "硬门禁" if c.get("gate_level", "hard") == "hard" else "诊断项"
        mark = "观测" if lvl == "诊断项" else ("区间内" if c["within_bound"] else "超出硬门禁")
        lines.append(f"| `{c['metric']}` | {lvl} | `{c['measured']}` | `{c['threshold']}` | {mark} |")

    vfr_note = f"，VFR/帧率差 `{st.get('fps_vfr_delta', 0.0)}`" if st.get("vfr_or_rate_mismatch") else ""
    lines.extend(
        [
            "",
            f"- **视频流**：`{st['video_codec']}` (`{st['pix_fmt']}`), `{st['width']}×{st['height']} @ {st['fps']}fps`{vfr_note}, 时长 `{st['video_duration_s']}s` (`{st['file_mib']} MiB`)",
            f"- **音频流**：`{st['audio_codec']}` `{st['sample_rate']}Hz` `{st['channels']}ch`, 时长 `{st['audio_duration_s']}s`, 音画差 `{st['av_delta_s']}s`",
            f"- **响度**：Integrated `{ld['integrated_lufs']} LUFS` / True Peak `{ld['true_peak_dbfs']} dBFS` / LRA `{ld['lra_lu']} LU`",
            f"- **背景稳定与画布观测（去底部字幕带）**：背景静态区帧间抖动中位 `{mt.get('bg_shimmer_mad_median', 0.0)}`（BC-58 守卫）；`MAD<0.35` 诊断静止占比 `{mt['static_ratio_mad_lt_035_pct']}%`，最长连续静止 `{mt['max_static_run_s_lt_035']}s`（区间 `{mt['longest_static_span_s']}`）",
            f"- **黑帧 / 黑块扫查（{bk['black_fps']}fps 共 {bk['sampled_frames']} 帧）**：异常纯黑帧 `{bk['pure_black_count']}`（容忍短缓冲 `{bk.get('brief_black_buffer_runs', 0)}` 段），半屏黑块 `{bk['half_black_tile_count']}`",
        ]
    )

    if exceeded:
        lines.extend(["", "## 二、超出硬门禁项", ""])
        for c in exceeded:
            lines.append(f"- `{c['metric']}`：实测 `{c['measured']}`（硬门禁 `{c['threshold']}`）")

    if mt.get("top_static_runs"):
        lines.extend(["", "## 三、最长连续静止区间 Top 5（仅诊断参考）", "", "| 排名 | 起始 | 结束 | 连续静止时长 |", "| :---: | :---: | :---: | :---: |"])
        for idx, run in enumerate(mt["top_static_runs"], 1):
            lines.append(f"| {idx} | `{run['start_s']}s` | `{run['end_s']}s` | `{run['duration_s']}s` |")

    if report.get("shot_static_ranking"):
        lines.extend(["", "## 四、分镜头静止占比排行（Top 8，诊断参考）", "", "| 镜头 | 区间 | 静止占比 (`MAD<0.35`) | 最长静止 | 中位 MAD |", "| :---: | :---: | :---: | :---: | :---: |"])
        for row in report["shot_static_ranking"][:8]:
            lines.append(
                f"| `{row['shot']}` | `{row['start_s']}–{row['end_s']}s` | `{row['static_ratio_mad_lt_035_pct']}%` | `{row['max_static_run_s_lt_035']}s` | `{row['mad_median']}` |"
            )

    if report.get("ending_voice_gaps"):
        eg = report["ending_voice_gaps"]
        lines.extend(
            [
                "",
                "## 五、结尾纯人声底噪实测 `〔工具测量〕`",
                "",
                f"- 抽干前 BGM 段 `{eg['pre_drain_s']}`：`{eg['pre_drain_rms_dbfs']} dBFS`",
                f"- 倒数第 2 停顿：`{eg['gap_penultimate_rms_dbfs']} dBFS` | 末句前停顿：`{eg['gap_last_rms_dbfs']} dBFS` | 末句人声：`{eg['last_line_voice_rms_dbfs']} dBFS` | 尾段：`{eg['post_last_line_tail_rms_dbfs']} dBFS`",
            ]
        )

    if report.get("mobile_boards"):
        lines.extend(["", "## 六、640×360 手机可读性缩图板", ""])
        for p in report["mobile_boards"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines).strip() + "\n"


def run_video_qa(
    video_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    timeline_path: str | Path | None = None,
    options: QaOptions | None = None,
    thresholds: dict[str, float] | None = None,
    toolchain: Toolchain | None = None,
) -> dict[str, Any]:
    """Execute full objective video QA audit and optionally write report + mobile boards."""
    vp = Path(video_path).expanduser().resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"Video not found: {vp}")

    tc = toolchain or discover_toolchain()
    if not tc.ffmpeg or not tc.ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required on PATH for qa-check.")

    opts = options or QaOptions()
    timeline: dict[str, Any] | None = None
    if timeline_path:
        tp = Path(timeline_path).expanduser().resolve()
        timeline = json.loads(tp.read_text(encoding="utf-8"))

    streams = probe_av_streams(vp, tc.ffprobe)
    native_fps = float(streams.get("fps") or 30.0)
    loudness: dict[str, float | None] = (
        measure_loudness(vp, tc.ffmpeg)
        if streams["has_audio"]
        else {
            "integrated_lufs": None,
            "lra_lu": None,
            "true_peak_dbfs": None,
        }
    )
    motion, mads, black = _scan_frames_ffmpeg(
        vp,
        tc.ffmpeg,
        motion_fps=opts.motion_fps,
        black_fps=opts.black_fps,
        native_fps=native_fps,
        subtitle_strip_ratio=opts.subtitle_strip_ratio,
        allow_brief_black_s=opts.allow_brief_black_s,
    )
    shot_ranking = (
        compute_shot_static_breakdown(mads, opts.motion_fps, timeline, default_fps=native_fps)
        if timeline
        else []
    )
    ending_gaps = (
        measure_ending_voice_gaps(
            vp,
            timeline,
            tc.ffmpeg,
            float(streams["video_duration_s"]),
            default_fps=native_fps,
        )
        if (timeline and streams["has_audio"])
        else None
    )
    checks = evaluate_qa_checks(
        streams,
        loudness,
        motion,
        black,
        thresholds=thresholds,
        allow_dark_split=opts.allow_dark_split,
    )
    hard_checks = [c for c in checks if c.get("gate_level", "hard") == "hard"]

    report: dict[str, Any] = {
        "schema_version": "qa_check_v2",
        "source_tag": "工具测量",
        "video_path": str(vp),
        "timeline_path": str(Path(timeline_path).expanduser().resolve()) if timeline_path else None,
        "streams": streams,
        "loudness": loudness,
        "motion": motion,
        "black_scan": black,
        "shot_static_ranking": shot_ranking,
        "ending_voice_gaps": ending_gaps,
        "checks": checks,
        "all_within_bounds": all(bool(c["within_bound"]) for c in hard_checks),
        "mobile_boards": [],
    }

    if out_dir is not None:
        od = Path(out_dir).expanduser().resolve()
        od.mkdir(parents=True, exist_ok=True)
        if opts.build_boards:
            report["mobile_boards"] = build_mobile_contact_boards(
                vp,
                od,
                tc.ffmpeg,
                timeline=timeline,
                duration_s=float(streams["video_duration_s"]),
                default_fps=native_fps,
                font_path=tc.chinese_font,
                cell_w=opts.board_cell_w,
                cell_h=opts.board_cell_h,
                cols=opts.board_cols,
                max_per_board=opts.board_max_cells,
            )
        (od / "qa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (od / "qa_report.md").write_text(render_qa_markdown(report), encoding="utf-8")

    return report
