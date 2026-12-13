"""Generalized, brand-agnostic Audio Quality Gate (`〔工具测量〕`).

Verifies three objective broadcast/editorial audio gates:
1. B3 (`check_bgm_ramps`): Detects abrupt single-frame BGM gain step-jumps
   (e.g., hard `if(between(...))` switches or >1.0 dB/frame cliffs); smooth linear ramps pass.
2. B4 (`check_sfx_spectral_flatness`): Pure NumPy/wave FFT spectral flatness (300–12kHz)
   and high-frequency (>4kHz) energy ratio check catching white-noise/`sisisi` hiss SFX.
3. Ending Pure-Voice (`check_ending_pure_voice`): Verifies BGM is drained on the final spoken
   line / pre-outro gap / trailing tail (<= -50.0 dBFS silence floor by default).
"""

from __future__ import annotations

import argparse
import ast
import bisect
import json
import math
import re
import subprocess
import sys
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_BGM_EXPR_RE = re.compile(r"volume='([^']+)':eval=frame(?:,[^\[;]*)?\[bgm\]")
_HARD_STEP_RE = re.compile(r"\bif\(\s*between\s*\(", flags=re.IGNORECASE)

_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "_if": lambda c, a, b=0.0: float(a) if float(c) != 0.0 else float(b),
    "lt": lambda a, b: 1.0 if float(a) < float(b) else 0.0,
    "gt": lambda a, b: 1.0 if float(a) > float(b) else 0.0,
    "lte": lambda a, b: 1.0 if float(a) <= float(b) else 0.0,
    "gte": lambda a, b: 1.0 if float(a) >= float(b) else 0.0,
    "eq": lambda a, b: 1.0 if float(a) == float(b) else 0.0,
    "between": lambda x, lo, hi: 1.0 if float(lo) <= float(x) <= float(hi) else 0.0,
    "min": lambda *xs: float(min(xs)),
    "max": lambda *xs: float(max(xs)),
    "clip": lambda x, lo, hi: float(min(max(float(x), float(lo)), float(hi))),
    "abs": lambda x: abs(float(x)),
    "exp": lambda x: math.exp(float(x)),
    "log": lambda x: math.log(max(float(x), 1e-12)),
    "sin": lambda x: math.sin(float(x)),
    "cos": lambda x: math.cos(float(x)),
    "pow": lambda a, b: math.pow(float(a), float(b)),
    "sqrt": lambda x: math.sqrt(max(float(x), 0.0)),
}

_ALLOWED_CONSTS: dict[str, float] = {
    "PI": math.pi,
    "E": math.e,
}


def gain_to_db(gain: float, *, floor_linear: float = 1e-3) -> float:
    """Convert linear amplitude gain to dB with `-60 dB` floor (`floor_linear=1e-3`)."""
    return 20.0 * math.log10(max(float(gain), floor_linear))


def _eval_ast_node(node: ast.AST, t_val: float) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, t_val)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "t":
            return t_val
        if node.id in _ALLOWED_CONSTS:
            return _ALLOWED_CONSTS[node.id]
        raise ValueError(f"Unsupported symbol in BGM expression: {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, t_val)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, t_val)
        right = _eval_ast_node(node.right, t_val)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right if abs(right) > 1e-12 else 0.0
        if isinstance(node.op, ast.Pow):
            return float(left**right)
        raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        fn = _ALLOWED_FUNCS.get(fn_name)
        if fn is None:
            raise ValueError(f"Unsupported function in BGM expression: {fn_name!r}")
        if fn_name == "_if" and len(node.args) >= 2:
            # Short-circuit evaluation avoids computing unused branches
            cond = _eval_ast_node(node.args[0], t_val)
            if cond != 0.0:
                return _eval_ast_node(node.args[1], t_val)
            return _eval_ast_node(node.args[2], t_val) if len(node.args) >= 3 else 0.0
        args = [_eval_ast_node(arg, t_val) for arg in node.args]
        return float(fn(*args))
    raise ValueError(f"Unsupported AST node in BGM expression: {type(node).__name__}")


def compile_ffmpeg_volume_expr(expr: str) -> Callable[[float], float]:
    """Safely compile an FFmpeg `volume` math expression into a `f(t) -> float` evaluator."""
    sanitized = re.sub(r"\bif\(", "_if(", expr.strip())
    tree = ast.parse(sanitized, mode="eval")
    return lambda t: _eval_ast_node(tree, float(t))


def extract_bgm_expr_from_graph(filter_graph: str) -> str | None:
    """Extract the FFmpeg `volume='...':eval=frame` expression feeding `[bgm]`."""
    m = _BGM_EXPR_RE.search(filter_graph)
    return m.group(1) if m else None


def _is_point_sequence(obj: Any) -> bool:
    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes, bytearray)):
        return False
    if not obj:
        return True
    first = obj[0]
    return (
        isinstance(first, Sequence)
        and not isinstance(first, (str, bytes, bytearray))
        and len(first) == 2
        and isinstance(first[0], (int, float))
        and isinstance(first[1], (int, float))
    )


def _compile_points_evaluator(pts: list[tuple[float, float]]) -> Callable[[float], float]:
    sorted_pts = sorted(pts, key=lambda item: item[0])
    ts = [p[0] for p in sorted_pts]
    vs = [p[1] for p in sorted_pts]

    def _eval(t: float) -> float:
        if not ts:
            return 0.0
        if t <= ts[0]:
            return vs[0]
        if t >= ts[-1]:
            return vs[-1]
        idx = bisect.bisect_right(ts, t)
        t0, v0 = ts[idx - 1], vs[idx - 1]
        t1, v1 = ts[idx], vs[idx]
        if t1 <= t0:
            return v1
        frac = (t - t0) / (t1 - t0)
        return v0 + (v1 - v0) * frac

    return _eval


def _resolve_envelope_source(
    mix_script_or_envelope: Any,
) -> tuple[Callable[[float], float], list[tuple[float, float]] | None, str | None, float | None]:
    """Normalize envelope points, FFmpeg expression, filter graph, file path, or callable."""
    if callable(mix_script_or_envelope):
        return mix_script_or_envelope, None, None, None

    if _is_point_sequence(mix_script_or_envelope):
        pts = [(float(p[0]), float(p[1])) for p in mix_script_or_envelope]
        inferred_total = max((p[0] for p in pts), default=0.0)
        return _compile_points_evaluator(pts), pts, None, inferred_total

    raw_text: str | None = None
    if isinstance(mix_script_or_envelope, Path):
        p = mix_script_or_envelope
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("bgm_envelope_pts"):
                pts = [(float(a), float(b)) for a, b in data["bgm_envelope_pts"]]
                inferred_total = max((pt[0] for pt in pts), default=0.0)
                return _compile_points_evaluator(pts), pts, None, inferred_total
            if isinstance(data, dict) and data.get("bgm_expr"):
                expr = str(data["bgm_expr"])
                return compile_ffmpeg_volume_expr(expr), None, expr, None
            raise ValueError(f"JSON file {p} does not contain 'bgm_envelope_pts' or 'bgm_expr'.")
        raw_text = p.read_text(encoding="utf-8")
    elif isinstance(mix_script_or_envelope, str):
        candidate_path = Path(mix_script_or_envelope)
        if "\n" not in mix_script_or_envelope and len(mix_script_or_envelope) < 260 and candidate_path.is_file():
            return _resolve_envelope_source(candidate_path)
        raw_text = mix_script_or_envelope

    if raw_text is None:
        raise TypeError(
            "mix_script_or_envelope must be envelope points [(t, g), ...], an FFmpeg volume expression/"
            "filter graph, a path to a filter/config/script file, or a callable f(t) -> float."
        )

    extracted = extract_bgm_expr_from_graph(raw_text)
    expr = extracted if extracted is not None else raw_text.strip()
    return compile_ffmpeg_volume_expr(expr), None, expr, None


def check_bgm_ramps(
    mix_script_or_envelope: Any,
    *,
    total_seconds: float | None = None,
    fps: float = 30.0,
    max_step_db: float = 1.0,
    min_linear_delta: float = 0.015,
) -> dict[str, Any]:
    """B3 gate: verify BGM gain envelope has zero single-frame abrupt step jumps.

    Checks both:
    - Hard-step expression patterns (e.g. `if(between(...))`)
    - Frame-by-frame evaluation across `[0, total_seconds]` at `1 / fps` for jumps exceeding
      both `min_linear_delta` and `max_step_db` in a single frame
    - Direct step discontinuities in raw envelope point lists `[(t, g), ...]`.
    """
    if fps <= 0.0:
        raise ValueError("fps must be positive")

    eval_fn, raw_pts, raw_expr, inferred_total = _resolve_envelope_source(mix_script_or_envelope)
    eval_total_s = float(total_seconds) if total_seconds is not None else (
        float(inferred_total) if inferred_total and inferred_total > 0.0 else 60.0
    )

    hard_step_patterns: list[str] = []
    if raw_expr and _HARD_STEP_RE.search(raw_expr):
        hard_step_patterns.append("if(between(...))")

    step_jumps: list[dict[str, Any]] = []
    max_db_found = 0.0
    seen_times: set[int] = set()

    # 1. Check raw control-point discontinuities (e.g., two points at the same timestamp with different gains)
    if raw_pts is not None and len(raw_pts) >= 2:
        sorted_raw = sorted(raw_pts, key=lambda x: x[0])
        dt_frame = 1.0 / fps
        for idx in range(len(sorted_raw) - 1):
            t0, v0 = sorted_raw[idx]
            t1, v1 = sorted_raw[idx + 1]
            if (t1 - t0) <= dt_frame + 1e-6:
                lin_delta = abs(v1 - v0)
                db0 = gain_to_db(v0)
                db1 = gain_to_db(v1)
                db_delta = abs(db1 - db0)
                if lin_delta > min_linear_delta:
                    max_db_found = max(max_db_found, db_delta)
                if lin_delta > min_linear_delta and db_delta > max_step_db:
                    bucket = round(t1 * fps)
                    seen_times.add(bucket)
                    step_jumps.append(
                        {
                            "time_s": round(t1, 3),
                            "prev_gain": round(v0, 5),
                            "curr_gain": round(v1, 5),
                            "prev_db": round(db0, 2),
                            "curr_db": round(db1, 2),
                            "delta_db": round(db1 - db0, 2),
                        }
                    )

    # 2. Frame-by-frame numerical sweep
    dt = 1.0 / fps
    n_steps = max(1, math.ceil(eval_total_s / dt))
    prev = float(eval_fn(0.0))
    for k in range(1, n_steps + 1):
        t = min(eval_total_s, k * dt)
        cur = float(eval_fn(t))
        lin_delta = abs(cur - prev)
        db_prev = gain_to_db(prev)
        db_cur = gain_to_db(cur)
        db_delta = abs(db_cur - db_prev)
        if lin_delta > min_linear_delta:
            max_db_found = max(max_db_found, db_delta)
        if lin_delta > min_linear_delta and db_delta > max_step_db:
            bucket = round(t * fps)
            if bucket not in seen_times:
                seen_times.add(bucket)
                step_jumps.append(
                    {
                        "time_s": round(t, 3),
                        "prev_gain": round(prev, 5),
                        "curr_gain": round(cur, 5),
                        "prev_db": round(db_prev, 2),
                        "curr_db": round(db_cur, 2),
                        "delta_db": round(db_cur - db_prev, 2),
                    }
                )
        prev = cur

    step_jumps.sort(key=lambda item: float(item["time_s"]))
    return {
        "check": "b3_bgm_ramps",
        "source_tag": "工具测量",
        "passed": len(step_jumps) == 0,
        "step_jump_count": len(step_jumps),
        "max_step_db_found": round(max_db_found, 3),
        "threshold_max_step_db": max_step_db,
        "min_linear_delta": min_linear_delta,
        "fps_evaluated": fps,
        "total_seconds_evaluated": round(eval_total_s, 3),
        "hard_step_patterns": hard_step_patterns,
        "step_jumps": step_jumps[:50],
    }


def _load_wav_mono_pure(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM WAV directly via stdlib `wave` + NumPy (no subprocess required)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0:
        return np.zeros(0, dtype=np.float64), sr

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_u8.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = raw_u8
        # Interpret as signed 32-bit left-aligned and scale by 2^31
        samples = padded.view("<i4").reshape(-1).astype(np.float64) / 2147483648.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples, sr


def _load_audio_mono(
    path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    start_s: float = 0.0,
    duration_s: float | None = None,
    target_sr: int = 48000,
) -> tuple[np.ndarray, int]:
    """Load mono float64 audio samples; uses pure `wave` for PCM WAV, `ffmpeg` for other containers."""
    if path.suffix.lower() == ".wav":
        try:
            samples, sr = _load_wav_mono_pure(path)
            if start_s > 0.0 or duration_s is not None:
                i0 = max(0, round(start_s * sr))
                i1 = len(samples) if duration_s is None else min(len(samples), i0 + round(duration_s * sr))
                samples = samples[i0:i1]
            return samples, sr
        except (wave.Error, ValueError):
            pass

    cmd = [ffmpeg_bin, "-v", "error"]
    if start_s > 0.0:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", str(path)]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-ac", "1", "-ar", str(target_sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64), target_sr


def analyze_sfx_spectrum(path: Path, *, ffmpeg_bin: str = "ffmpeg") -> dict[str, Any]:
    """Compute spectral flatness (300–12kHz), >4kHz energy share, and audible duration for one SFX."""
    samples, sr = _load_audio_mono(path, ffmpeg_bin=ffmpeg_bin, duration_s=30.0)
    if len(samples) < 8 or float(np.max(np.abs(samples))) < 1e-8:
        return {
            "file": path.name,
            "path": str(path),
            "sample_rate": sr,
            "spectral_flatness": 0.0,
            "hf_energy_ratio_gt_4khz": 0.0,
            "audible_duration_s": 0.0,
        }

    power = np.abs(np.fft.rfft(samples)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(len(samples), 1.0 / sr)
    band_mask = (freqs > 300.0) & (freqs < min(12000.0, sr * 0.49))
    if np.any(band_mask):
        band_power = power[band_mask]
        flatness = float(np.exp(np.mean(np.log(band_power))) / np.mean(band_power))
    else:
        flatness = 0.0

    total_energy = float(np.sum(power))
    hf_energy = float(np.sum(power[freqs > 4000.0])) if np.any(freqs > 4000.0) else 0.0
    hf_ratio = hf_energy / total_energy if total_energy > 0.0 else 0.0

    env = np.abs(samples)
    peak = float(np.max(env))
    audible_idx = np.where(env > peak * 0.10)[0]
    audible_dur = float((audible_idx[-1] - audible_idx[0]) / sr) if len(audible_idx) >= 2 else 0.0

    return {
        "file": path.name,
        "path": str(path),
        "sample_rate": sr,
        "spectral_flatness": round(flatness, 5),
        "hf_energy_ratio_gt_4khz": round(hf_ratio, 4),
        "audible_duration_s": round(audible_dur, 4),
    }


def check_sfx_spectral_flatness(
    sfx_paths: Sequence[Path | str] | Path | str,
    *,
    max_flatness: float = 0.04,
    max_hf_ratio: float = 0.35,
    min_hiss_duration_s: float = 0.05,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """B4 gate: catch white-noise/`sisisi` hiss SFX using pure NumPy/wave FFT flatness & >4kHz ratio.

    Short dry transient clicks (audible duration <= `min_hiss_duration_s`, default 50ms) naturally have
    broad impulse spectra and are not classified as sustained hiss.
    """
    if isinstance(sfx_paths, (Path, str)):
        raw_list: list[Path] = [Path(sfx_paths)]
    else:
        raw_list = [Path(p) for p in sfx_paths]

    paths: list[Path] = []
    for p in raw_list:
        if p.is_dir():
            paths.extend(sorted(p.glob("*.wav")))
        else:
            paths.append(p)

    items: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            entry = {
                "file": p.name,
                "path": str(p),
                "sample_rate": 0,
                "spectral_flatness": 0.0,
                "hf_energy_ratio_gt_4khz": 0.0,
                "audible_duration_s": 0.0,
                "passed": False,
                "reason": "file_not_found",
            }
            items.append(entry)
            flagged.append(entry)
            continue

        metrics = analyze_sfx_spectrum(p, ffmpeg_bin=ffmpeg_bin)
        flat = float(metrics["spectral_flatness"])
        hf = float(metrics["hf_energy_ratio_gt_4khz"])
        dur = float(metrics["audible_duration_s"])

        reasons: list[str] = []
        if dur > min_hiss_duration_s:
            if flat > max_flatness:
                reasons.append(f"flatness={flat:.4f}>{max_flatness}")
            if hf > max_hf_ratio:
                reasons.append(f"hf_ratio={hf:.3f}>{max_hf_ratio}")
        passed = len(reasons) == 0
        entry = {
            **metrics,
            "passed": passed,
            "reason": "clean" if passed else "; ".join(reasons),
        }
        items.append(entry)
        if not passed:
            flagged.append(entry)

    return {
        "check": "b4_sfx_spectral_flatness",
        "source_tag": "工具测量",
        "passed": len(flagged) == 0,
        "total_checked": len(items),
        "flagged_count": len(flagged),
        "thresholds": {
            "max_flatness": max_flatness,
            "max_hf_ratio": max_hf_ratio,
            "min_hiss_duration_s": min_hiss_duration_s,
        },
        "flagged_files": [str(item["file"]) for item in flagged],
        "items": items,
    }


def _load_timeline(timeline: dict[str, Any] | Path | str) -> dict[str, Any]:
    if isinstance(timeline, dict):
        return timeline
    return dict(json.loads(Path(timeline).read_text(encoding="utf-8")))


def _line_bounds_s(ln: dict[str, Any], fps: float) -> tuple[float, float]:
    s = float(ln["start"]) if "start" in ln else float(ln["startFrame"]) / fps
    e = float(ln["end"]) if "end" in ln else float(ln["endFrame"]) / fps
    return s, max(s, e)


def check_ending_pure_voice(
    audio_or_video_path: Path | str,
    timeline: dict[str, Any] | Path | str,
    ffmpeg_bin: str = "ffmpeg",
    *,
    max_gap_dbfs: float = -50.0,
    envelope_or_expr: Any | None = None,
) -> dict[str, Any]:
    """Verify BGM is drained on the final line / pre-outro gap / trailing tail (pure-voice sign-off)."""
    media_path = Path(audio_or_video_path)
    tl = _load_timeline(timeline)
    lines = list(tl.get("lines") or [])
    fps = float(tl.get("fps") or 30.0)
    if not lines:
        return {
            "check": "ending_pure_voice",
            "source_tag": "工具测量",
            "passed": False,
            "threshold_max_gap_dbfs": max_gap_dbfs,
            "last_line_index": None,
            "last_line_window_s": None,
            "gap_before_last_line_dbfs": None,
            "last_line_voice_dbfs": None,
            "trailing_tail_dbfs": None,
            "envelope_last_line_max_db": None,
            "reasons": ["timeline contains no lines"],
        }

    last_ln = lines[-1]
    last_s, last_e = _line_bounds_s(last_ln, fps)
    prev_ln = lines[-2] if len(lines) >= 2 else None
    prev_s, prev_e = _line_bounds_s(prev_ln, fps) if prev_ln is not None else (0.0, 0.0)

    win_start = max(0.0, (prev_s if prev_ln is not None else last_s) - 0.5)
    samples, sr = _load_audio_mono(media_path, ffmpeg_bin=ffmpeg_bin, start_s=win_start)
    audio_end_s = win_start + (len(samples) / sr if sr > 0 else 0.0)
    total_s = float(tl.get("totalSeconds") or audio_end_s)
    tail_end_s = min(audio_end_s, total_s) - 0.02

    def _rms_dbfs(a_s: float, b_s: float) -> float | None:
        if b_s <= a_s + 0.02 or sr <= 0:
            return None
        i0 = max(0, round((a_s - win_start) * sr))
        i1 = min(len(samples), round((b_s - win_start) * sr))
        seg = samples[i0:i1]
        if len(seg) == 0:
            return None
        rms = float(np.sqrt(np.mean(seg * seg)))
        return -140.0 if rms < 1e-7 else round(20.0 * math.log10(rms), 2)

    gap_dbfs = _rms_dbfs(prev_e + 0.04, last_s - 0.04) if prev_ln is not None else None
    voice_dbfs = _rms_dbfs(last_s, last_e)
    tail_dbfs = _rms_dbfs(last_e + 0.08, tail_end_s)

    env_last_max_db: float | None = None
    reasons: list[str] = []

    if gap_dbfs is not None and gap_dbfs > max_gap_dbfs:
        reasons.append(f"pre_last_line_gap={gap_dbfs:.2f} dBFS > {max_gap_dbfs:.1f} dBFS")
    if tail_dbfs is not None and tail_dbfs > max_gap_dbfs:
        reasons.append(f"trailing_tail={tail_dbfs:.2f} dBFS > {max_gap_dbfs:.1f} dBFS")
    if gap_dbfs is None and tail_dbfs is None:
        reasons.append("no measurable pre-outro gap or trailing silence window")

    if envelope_or_expr is not None:
        eval_fn, _, _, _ = _resolve_envelope_source(envelope_or_expr)
        dt = 1.0 / max(1.0, fps)
        n_steps = max(1, math.ceil((last_e - last_s) / dt))
        max_env_gain = max(float(eval_fn(last_s + j * dt)) for j in range(n_steps + 1))
        env_last_max_db = round(gain_to_db(max_env_gain), 2)
        if max_env_gain >= 0.003:
            reasons.append(f"bgm_envelope_on_last_line={env_last_max_db:.2f} dB >= -50.5 dB")

    return {
        "check": "ending_pure_voice",
        "source_tag": "工具测量",
        "passed": len(reasons) == 0,
        "threshold_max_gap_dbfs": max_gap_dbfs,
        "last_line_index": last_ln.get("i"),
        "last_line_window_s": [round(last_s, 3), round(last_e, 3)],
        "gap_before_last_line_dbfs": gap_dbfs,
        "last_line_voice_dbfs": voice_dbfs,
        "trailing_tail_dbfs": tail_dbfs,
        "envelope_last_line_max_db": env_last_max_db,
        "reasons": reasons,
    }


def run_audio_gate(
    *,
    mix_script_or_envelope: Any | None = None,
    sfx_paths: Sequence[Path | str] | Path | str | None = None,
    audio_or_video_path: Path | str | None = None,
    timeline: dict[str, Any] | Path | str | None = None,
    ffmpeg_bin: str = "ffmpeg",
    fps: float | None = None,
    total_seconds: float | None = None,
    max_step_db: float = 1.0,
    min_linear_delta: float = 0.015,
    max_flatness: float = 0.04,
    max_hf_ratio: float = 0.35,
    min_hiss_duration_s: float = 0.05,
    max_gap_dbfs: float = -50.0,
) -> dict[str, Any]:
    """Run all configured audio quality gate checks and return a unified structured report."""
    loaded_tl: dict[str, Any] | None = _load_timeline(timeline) if timeline is not None else None
    resolved_fps = float(fps) if fps is not None else float((loaded_tl or {}).get("fps") or 30.0)
    resolved_total = (
        float(total_seconds)
        if total_seconds is not None
        else (float(loaded_tl["totalSeconds"]) if loaded_tl and "totalSeconds" in loaded_tl else None)
    )

    checks: list[dict[str, Any]] = []

    if mix_script_or_envelope is not None:
        checks.append(
            check_bgm_ramps(
                mix_script_or_envelope,
                total_seconds=resolved_total,
                fps=resolved_fps,
                max_step_db=max_step_db,
                min_linear_delta=min_linear_delta,
            )
        )

    if sfx_paths is not None:
        checks.append(
            check_sfx_spectral_flatness(
                sfx_paths,
                max_flatness=max_flatness,
                max_hf_ratio=max_hf_ratio,
                min_hiss_duration_s=min_hiss_duration_s,
                ffmpeg_bin=ffmpeg_bin,
            )
        )

    if audio_or_video_path is not None and loaded_tl is not None:
        checks.append(
            check_ending_pure_voice(
                audio_or_video_path,
                loaded_tl,
                ffmpeg_bin=ffmpeg_bin,
                max_gap_dbfs=max_gap_dbfs,
                envelope_or_expr=mix_script_or_envelope,
            )
        )

    failed = [str(c["check"]) for c in checks if not c.get("passed", False)]
    return {
        "source_tag": "工具测量",
        "all_passed": len(checks) > 0 and len(failed) == 0,
        "checks_run": len(checks),
        "failed_checks": failed,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run brand-agnostic Video-REA-Studio Audio Gate checks (B3/B4/Ending).")
    ap.add_argument("--mix", default="", help="Path to filter graph .txt, mix_config .json, or BGM volume expression.")
    ap.add_argument("--sfx", nargs="*", default=None, help="SFX WAV paths or directories to scan for B4 hiss.")
    ap.add_argument("--media", default="", help="Rendered audio or video path for ending pure-voice check.")
    ap.add_argument("--timeline", default="", help="Timeline JSON path.")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg binary path.")
    ap.add_argument("--fps", type=float, default=None, help="Override evaluation FPS.")
    ap.add_argument("--max-step-db", type=float, default=1.0)
    ap.add_argument("--max-flatness", type=float, default=0.04)
    ap.add_argument("--max-hf-ratio", type=float, default=0.35)
    ap.add_argument("--max-gap-dbfs", type=float, default=-50.0)
    ap.add_argument("--out", default="", help="Optional JSON output report path.")
    args = ap.parse_args(argv)

    report = run_audio_gate(
        mix_script_or_envelope=Path(args.mix) if args.mix and Path(args.mix).is_file() else (args.mix or None),
        sfx_paths=args.sfx,
        audio_or_video_path=args.media or None,
        timeline=args.timeline or None,
        ffmpeg_bin=args.ffmpeg,
        fps=args.fps,
        max_step_db=args.max_step_db,
        max_flatness=args.max_flatness,
        max_hf_ratio=args.max_hf_ratio,
        max_gap_dbfs=args.max_gap_dbfs,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    print(rendered)
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
