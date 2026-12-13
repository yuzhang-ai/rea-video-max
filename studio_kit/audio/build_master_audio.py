"""Generic broadcast stereo master audio mixer.

Features:
- Continuous piecewise-linear BGM envelope (zero cliff steps, B3 compliant)
- Sparse BGM scheduling mode (`coverage_mode: "sparse"` or explicit `bgm_segments`)
  targeting 33-37% coverage and 13-20 dB vocal ducking with smooth linear ramps (>= 0.25s)
- Backward compatible with continuous ramp configs (`bgm_envelope_pts` or default continuous envelope)
- Vocal-pocket BGM EQ (`equalizer=f=1500:t=o:w=3:g=-6` by default)
- Low-pass dry tactile SFX cues (zero white-noise hiss, B4 compliant)
- Smooth ending BGM drain before the final sign-off so the outro is pure voice
- 2-pass linear loudness calibration (`loudnorm` targeting -14.0 LUFS / -1.7 dBTP, B5 compliant)

Config JSON schema (`mix_config.json`):
{
  "coverage_mode": "sparse",
  "target_coverage": 0.35,
  "bgm_tracks": [
    {"path": "bgm_main.mp3", "start_s": 0.0, "end_s": 180.0, "trim_offset_s": 0.0, "fade_in_s": 0.0, "fade_out_s": 2.5}
  ],
  "bgm_segments": [
    {"start_s": 4.0, "end_s": 32.0, "duck_db": -16.5, "peak_db": -11.5}
  ],
  "bgm_eq": "equalizer=f=1500:t=o:w=3:g=-6",
  "sfx_dir": "studio_kit/audio/sfx_clean",
  "sfx_events": [
    {"frame": 120, "file": "wood_tap.wav", "volume": 0.20, "lowpass_hz": 1200}
  ],
  "target_lufs": -14.0,
  "target_tp": -1.7,
  "target_lra": 11.0,
  "loudnorm_two_pass": true
}
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def db_to_linear(db_value: float) -> float:
    """Convert dB gain (or positive attenuation magnitude) to linear amplitude in (0, 1]."""
    signed_db = -abs(db_value) if db_value > 0.0 else db_value
    return float(10.0 ** (signed_db / 20.0))


def build_piecewise_expr(pts: list[tuple[float, float]]) -> str:
    """Generate a continuous piecewise-linear FFmpeg volume expression with ZERO step discontinuities."""
    clean: list[tuple[float, float]] = []
    for t, v in sorted(pts, key=lambda x: x[0]):
        if clean and abs(t - clean[-1][0]) < 1e-3:
            clean[-1] = (round(t, 3), round(v, 4))
        else:
            clean.append((round(t, 3), round(v, 4)))

    if not clean:
        return "0.0000"
    expr = f"{clean[-1][1]:.4f}"
    for idx in range(len(clean) - 2, -1, -1):
        t0, v0 = clean[idx]
        t1, v1 = clean[idx + 1]
        if abs(v1 - v0) < 1e-5:
            seg = f"{v0:.4f}"
        else:
            dt = max(0.01, t1 - t0)
            dv = v1 - v0
            sign = "+" if dv >= 0 else "-"
            seg = f"({v0:.4f}{sign}{abs(dv):.4f}*(t-{t0:.3f})/{dt:.3f})"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return expr


def _line_span_s(ln: dict[str, Any], fps: float) -> tuple[float, float]:
    s = float(ln["start"]) if "start" in ln else float(ln["startFrame"]) / fps
    e = float(ln["end"]) if "end" in ln else float(ln["endFrame"]) / fps
    return s, max(s, e)


def default_envelope_from_timeline(
    timeline: dict[str, Any],
    *,
    base_vol: float = 0.08,
    breath_vol: float = 0.145,
    drain_seconds: float = 3.0,
) -> list[tuple[float, float]]:
    """Build a safe default smooth continuous BGM envelope (fade-in at shot 2, act breaths, outro drain)."""
    fps = float(timeline.get("fps") or 30.0)
    total_s = float(timeline.get("totalSeconds") or 0.0)
    shots = list(timeline.get("shots") or [])
    acts = list(timeline.get("acts") or [])
    lines = list(timeline.get("lines") or [])

    t_in = float(shots[1]["startFrame"]) / fps if len(shots) > 1 else 0.0
    pts: list[tuple[float, float]] = [(0.0, 0.0), (t_in, 0.0), (t_in + 0.80, base_vol)]

    # Gentle >=0.25s breaths on Act 2..N boundaries
    for act in acts[1:]:
        a_start = float(act["startFrame"]) / fps
        first_ln = next((ln for ln in lines if int(ln.get("act", 0)) == int(act["act"])), None)
        a_end = float(first_ln["startFrame"]) / fps if first_ln else a_start + 0.80
        if a_end - a_start >= 0.55:
            pts.extend(
                [
                    (a_start, base_vol),
                    (a_start + 0.25, breath_vol),
                    (max(a_start + 0.28, a_end - 0.25), breath_vol),
                    (a_end, base_vol),
                ]
            )

    # Drain BGM smoothly over `drain_seconds` starting at line[-3] so the final sign-off is pure voice
    t_drain = float(lines[-3]["startFrame"]) / fps if len(lines) >= 3 else max(0.0, total_s - drain_seconds - 2.0)
    pts.extend([(t_drain, base_vol), (min(total_s, t_drain + drain_seconds), 0.0), (total_s, 0.0)])
    return pts


def _compute_silent_gaps(
    speech_spans: list[tuple[float, float]],
    window_start: float,
    window_end: float,
) -> list[tuple[float, float]]:
    """Return complement intervals inside `[window_start, window_end]` where no speech line is active."""
    if window_end <= window_start:
        return []
    clipped: list[tuple[float, float]] = []
    for s, e in sorted(speech_spans):
        cs = max(window_start, s)
        ce = min(window_end, e)
        if ce > cs:
            if clipped and cs <= clipped[-1][1]:
                clipped[-1] = (clipped[-1][0], max(clipped[-1][1], ce))
            else:
                clipped.append((cs, ce))
    gaps: list[tuple[float, float]] = []
    cursor = window_start
    for cs, ce in clipped:
        if cs > cursor:
            gaps.append((cursor, cs))
        cursor = max(cursor, ce)
    if window_end > cursor:
        gaps.append((cursor, window_end))
    return gaps


def _auto_sparse_segments(
    timeline: dict[str, Any],
    *,
    target_coverage: float = 0.35,
    duck_db: float = -16.5,
    peak_db: float = -11.5,
) -> list[dict[str, float]]:
    """Auto-place sparse BGM beds hitting `target_coverage` (default 35%) with pure-voice ending."""
    fps = float(timeline.get("fps") or 30.0)
    total_s = float(timeline.get("totalSeconds") or 0.0)
    if total_s <= 2.0:
        return []

    shots = list(timeline.get("shots") or [])
    acts = list(timeline.get("acts") or [])
    lines = list(timeline.get("lines") or [])

    if lines:
        last_start, _ = _line_span_s(lines[-1], fps)
        bgm_cutoff_s = max(0.0, last_start - 0.20)
    else:
        bgm_cutoff_s = max(0.0, total_s - 2.5)

    intro_start_s = 0.0
    if len(shots) > 1:
        s2 = float(shots[1]["startFrame"]) / fps
        if 0.0 < s2 <= total_s * 0.15:
            intro_start_s = s2

    avail = max(0.0, bgm_cutoff_s - intro_start_s)
    desired_active = min(avail, max(0.0, total_s * target_coverage))
    if desired_active < 1.5:
        return []

    # Choose 1..4 musical beds based on acts and duration
    if len(acts) >= 2 and desired_active >= 8.0 and avail >= desired_active + 3.0:
        n_beds = min(len(acts), 4 if total_s >= 180.0 else 3)
        while n_beds > 1 and (desired_active / n_beds < 3.5 or avail - desired_active < n_beds * 1.5):
            n_beds -= 1
    elif desired_active >= 10.0 and avail >= desired_active + 3.0:
        n_beds = 2
    else:
        n_beds = 1

    bed_dur = desired_active / n_beds
    durs = [bed_dur] * n_beds
    silence_budget = max(0.0, avail - desired_active)
    min_gap = min(3.0, silence_budget / max(1, n_beds)) if n_beds > 1 else 0.0

    if len(acts) >= n_beds:
        ideals = [float(acts[k]["startFrame"]) / fps for k in range(n_beds)]
        ideals[0] = max(intro_start_s, ideals[0])
    else:
        step = avail / n_beds
        ideals = [intro_start_s + k * step for k in range(n_beds)]

    starts = list(ideals)
    starts[0] = max(intro_start_s, starts[0])
    for k in range(1, n_beds):
        starts[k] = max(starts[k], starts[k - 1] + durs[k - 1] + min_gap)

    if starts[-1] + durs[-1] > bgm_cutoff_s:
        starts[-1] = bgm_cutoff_s - durs[-1]
        for k in range(n_beds - 2, -1, -1):
            starts[k] = min(starts[k], starts[k + 1] - min_gap - durs[k])
    if starts[0] < intro_start_s:
        shift = intro_start_s - starts[0]
        starts = [s + shift for s in starts]

    segments: list[dict[str, float]] = []
    for s, d in zip(starts, durs):
        seg_s = round(max(0.0, s), 3)
        seg_e = round(min(bgm_cutoff_s, s + d), 3)
        if seg_e - seg_s >= 1.0:
            segments.append(
                {
                    "start_s": seg_s,
                    "end_s": seg_e,
                    "duck_db": duck_db,
                    "peak_db": peak_db,
                }
            )
    return segments


def build_sparse_bgm_envelope(
    timeline: dict[str, Any],
    *,
    bgm_segments: list[dict[str, Any]] | None = None,
    target_coverage: float = 0.35,
    duck_db: float = -16.5,
    peak_db: float = -11.5,
    min_ramp_s: float = 0.35,
    fade_in_s: float = 0.65,
    fade_out_s: float = 1.20,
) -> list[tuple[float, float]]:
    """Build a smooth piecewise-linear sparse BGM envelope with vocal ducking and zero B3 steps.

    - Supports explicit `bgm_segments: [{start_s, end_s, duck_db, peak_db}]` OR automatic
      act-aware placement targeting `target_coverage` (default `0.35`, within 33-37%).
    - Every fade and duck/swell ramp is >= `max(0.25, min_ramp_s)` and slope-limited so
      per-frame gain jumps stay well below B3 hard-step thresholds at 25/30/60 fps.
    """
    fps = float(timeline.get("fps") or 30.0)
    total_s = float(timeline.get("totalSeconds") or 0.0)
    lines = list(timeline.get("lines") or [])
    speech_spans = [_line_span_s(ln, fps) for ln in lines]

    raw_segs = (
        list(bgm_segments)
        if bgm_segments is not None
        else _auto_sparse_segments(
            timeline,
            target_coverage=target_coverage,
            duck_db=duck_db,
            peak_db=peak_db,
        )
    )
    if not raw_segs or total_s <= 0.0:
        return [(0.0, 0.0), (round(max(0.0, total_s), 3), 0.0)]

    # Clamp & ensure non-overlapping segments sorted by start_s
    norm_segs: list[dict[str, Any]] = []
    for seg in sorted(raw_segs, key=lambda x: float(x["start_s"])):
        s = max(0.0, min(total_s, float(seg["start_s"])))
        e = max(s, min(total_s, float(seg["end_s"])))
        if norm_segs and s < norm_segs[-1]["end_s"]:
            s = norm_segs[-1]["end_s"]
        if e - s < 0.6:
            continue
        item = dict(seg)
        item["start_s"] = s
        item["end_s"] = e
        norm_segs.append(item)

    ramp_floor = max(0.25, min_ramp_s)
    # Max linear slope (0.28/s) guarantees <0.012 linear delta per frame even at 25fps (B3 safe).
    max_linear_slope = 0.28

    pts: list[tuple[float, float]] = [(0.0, 0.0)]

    def _add_pt(t_val: float, g_val: float) -> None:
        t_r = round(max(0.0, min(total_s, t_val)), 3)
        g_r = round(max(0.0, g_val), 4)
        if pts and t_r < pts[-1][0]:
            return
        if pts and abs(t_r - pts[-1][0]) < 1e-3:
            pts[-1] = (t_r, g_r)
        else:
            pts.append((t_r, g_r))

    for seg in norm_segs:
        s = float(seg["start_s"])
        e = float(seg["end_s"])
        seg_dur = e - s
        seg_duck_db = float(seg.get("duck_db", duck_db))
        seg_peak_db = float(seg.get("peak_db", peak_db))
        duck_gain = db_to_linear(seg_duck_db)
        peak_gain = max(duck_gain, db_to_linear(seg_peak_db))

        fi = max(ramp_floor, float(seg.get("fade_in_s", fade_in_s)), duck_gain / max_linear_slope)
        fo = max(ramp_floor, float(seg.get("fade_out_s", fade_out_s)), duck_gain / max_linear_slope)
        if fi + fo > seg_dur * 0.85:
            scale = (seg_dur * 0.85) / max(1e-6, fi + fo)
            fi = max(0.25, fi * scale)
            fo = max(0.25, fo * scale)
            if fi + fo >= seg_dur:
                fi = seg_dur * 0.45
                fo = seg_dur * 0.45

        body_s = s + fi
        body_e = e - fo
        internal_ramp = max(
            ramp_floor,
            float(seg.get("ramp_s", ramp_floor)),
            abs(peak_gain - duck_gain) / max_linear_slope,
        )

        _add_pt(s, 0.0)
        _add_pt(body_s, duck_gain)

        if body_e > body_s + 0.05 and peak_gain > duck_gain + 1e-4:
            gaps = _compute_silent_gaps(speech_spans, body_s, body_e)
            for gs, ge in gaps:
                if ge - gs >= 2.0 * internal_ramp + 0.08:
                    _add_pt(gs, duck_gain)
                    _add_pt(gs + internal_ramp, peak_gain)
                    _add_pt(ge - internal_ramp, peak_gain)
                    _add_pt(ge, duck_gain)

        _add_pt(body_e, duck_gain)
        _add_pt(e, 0.0)

    _add_pt(total_s, 0.0)
    return pts


def evaluate_piecewise_pts(pts: list[tuple[float, float]], t: float) -> float:
    """Evaluate piecewise-linear envelope control points at timestamp `t` (seconds)."""
    if not pts:
        return 0.0
    if t <= pts[0][0]:
        return float(pts[0][1])
    for idx in range(len(pts) - 1):
        t0, v0 = pts[idx]
        t1, v1 = pts[idx + 1]
        if t <= t1:
            if t1 <= t0:
                return float(v1)
            frac = (t - t0) / (t1 - t0)
            return float(v0 + (v1 - v0) * frac)
    return float(pts[-1][1])


def measure_envelope_metrics(
    pts: list[tuple[float, float]],
    timeline: dict[str, Any],
    *,
    active_thresh: float = 0.005,
) -> dict[str, Any]:
    """Measure coverage ratio, vocal ducking dB, and ending BGM gain for an envelope."""
    fps = float(timeline.get("fps") or 30.0)
    total_s = float(timeline.get("totalSeconds") or 0.0)
    lines = list(timeline.get("lines") or [])
    if total_s <= 0.0:
        return {
            "coverage_ratio": 0.0,
            "active_seconds": 0.0,
            "vocal_duck_db_median": None,
            "ending_last_line_max_gain": 0.0,
        }

    dt = 1.0 / max(1.0, fps)
    n_steps = max(1, round(total_s / dt))
    active_steps = 0
    for k in range(n_steps):
        if evaluate_piecewise_pts(pts, k * dt) >= active_thresh:
            active_steps += 1
    active_s = active_steps * dt
    coverage = active_s / total_s

    speech_gains: list[float] = []
    for ln in lines:
        ls, le = _line_span_s(ln, fps)
        mid = 0.5 * (ls + le)
        g = evaluate_piecewise_pts(pts, mid)
        if g >= active_thresh:
            speech_gains.append(g)

    vocal_duck_db: float | None = None
    if speech_gains:
        speech_gains.sort()
        med_g = speech_gains[len(speech_gains) // 2]
        vocal_duck_db = round(-20.0 * math.log10(max(med_g, 1e-6)), 2)

    ending_max = 0.0
    if lines:
        ls, le = _line_span_s(lines[-1], fps)
        steps_last = max(1, math.ceil((le - ls) / dt))
        ending_max = max(evaluate_piecewise_pts(pts, ls + j * dt) for j in range(steps_last + 1))

    return {
        "coverage_ratio": round(coverage, 4),
        "active_seconds": round(active_s, 3),
        "vocal_duck_db_median": vocal_duck_db,
        "ending_last_line_max_gain": round(ending_max, 5),
    }


def resolve_bgm_envelope(timeline: dict[str, Any], cfg: dict[str, Any]) -> list[tuple[float, float]]:
    """Resolve BGM envelope points from config (explicit points, sparse mode, or continuous default)."""
    raw_pts = cfg.get("bgm_envelope_pts")
    if raw_pts:
        return [(float(a), float(b)) for a, b in raw_pts]

    coverage_mode = str(cfg.get("coverage_mode") or "").strip().lower()
    explicit_segments = cfg.get("bgm_segments")
    if explicit_segments is not None or coverage_mode == "sparse":
        return build_sparse_bgm_envelope(
            timeline,
            bgm_segments=list(explicit_segments) if explicit_segments is not None else None,
            target_coverage=float(cfg.get("target_coverage", 0.35)),
            duck_db=float(cfg.get("sparse_duck_db", cfg.get("duck_db", -16.5))),
            peak_db=float(cfg.get("sparse_peak_db", cfg.get("peak_db", -11.5))),
            min_ramp_s=float(cfg.get("min_ramp_s", 0.35)),
            fade_in_s=float(cfg.get("sparse_fade_in_s", 0.65)),
            fade_out_s=float(cfg.get("sparse_fade_out_s", 1.20)),
        )

    return default_envelope_from_timeline(timeline)


def parse_loudnorm_pass1_json(stderr_text: str) -> dict[str, float] | None:
    """Parse FFmpeg `loudnorm=print_format=json` summary block from stderr."""
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.DOTALL)
    if not matches:
        return None
    try:
        raw = json.loads(matches[-1])
        parsed = {
            "input_i": float(raw["input_i"]),
            "input_tp": float(raw["input_tp"]),
            "input_lra": float(raw["input_lra"]),
            "input_thresh": float(raw["input_thresh"]),
            "target_offset": float(raw["target_offset"]),
        }
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    if not all(math.isfinite(v) for v in parsed.values()):
        return None
    return parsed


def build_loudnorm_pass2_filter(
    measured: dict[str, float],
    *,
    target_lufs: float = -14.0,
    target_tp: float = -1.7,
    target_lra: float = 11.0,
) -> str:
    """Build exact 2-pass linear FFmpeg loudnorm filter string from Pass-1 measurements."""
    return (
        f"loudnorm=I={target_lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"
        f":measured_I={measured['input_i']:.2f}"
        f":measured_TP={measured['input_tp']:.2f}"
        f":measured_LRA={measured['input_lra']:.2f}"
        f":measured_thresh={measured['input_thresh']:.2f}"
        f":offset={measured['target_offset']:.2f}"
        f":linear=true:print_format=summary,aresample=48000"
    )


def build_mix_filter_graph(
    timeline: dict[str, Any],
    cfg: dict[str, Any],
    voice_path: Path,
    *,
    loudnorm_filter: str | None = None,
) -> tuple[list[str], list[str], list[tuple[float, float]]]:
    """Construct FFmpeg inputs, filter_complex chains, and resolved BGM envelope points."""
    fps = float(timeline.get("fps") or 30.0)
    total_s = float(timeline["totalSeconds"])

    pts = resolve_bgm_envelope(timeline, cfg)
    bgm_expr = build_piecewise_expr(pts)
    bgm_eq = str(cfg.get("bgm_eq") or "equalizer=f=1500:t=o:w=3:g=-6")

    inputs: list[str] = ["-i", str(voice_path.resolve())]
    filters: list[str] = ["[0:a]aresample=48000,aformat=channel_layouts=stereo,volume=1.0[v]"]

    bgm_tracks = list(cfg.get("bgm_tracks") or [])
    bgm_labels: list[str] = []
    for idx, tr in enumerate(bgm_tracks):
        # Voice is input 0; each BGM track is input (1 + idx) regardless of -stream_loop flags.
        in_idx = 1 + idx
        inputs += ["-stream_loop", "-1", "-i", str(Path(tr["path"]).resolve())]
        trim_off = float(tr.get("trim_offset_s", 0.0))
        start_s = float(tr.get("start_s", 0.0))
        end_s = float(tr.get("end_s", total_s))
        dur_s = max(1.0, end_s - start_s)
        fin = float(tr.get("fade_in_s", 0.0))
        fout = float(tr.get("fade_out_s", 0.0))
        chain = [
            "aresample=48000",
            "aformat=channel_layouts=stereo",
            f"atrim={trim_off:.2f}:{trim_off + dur_s:.2f}",
            "asetpts=PTS-STARTPTS",
        ]
        if fin > 0:
            chain.append(f"afade=t=in:st=0:d={fin:.2f}")
        if fout > 0 and dur_s > fout + 0.1:
            chain.append(f"afade=t=out:st={dur_s - fout:.2f}:d={fout:.2f}")
        if start_s > 0:
            ms = round(start_s * 1000)
            chain.append(f"adelay={ms}|{ms}")
        lbl = f"b{idx}"
        filters.append(f"[{in_idx}:a]{','.join(chain)}[{lbl}]")
        bgm_labels.append(f"[{lbl}]")

    mix_buses = ["[v]"]
    if bgm_labels:
        eq_part = f",{bgm_eq}" if bgm_eq else ""
        if len(bgm_labels) == 1:
            filters.append(
                f"{bgm_labels[0]}atrim=0:{total_s:.3f},volume='{bgm_expr}':eval=frame{eq_part}[bgm]"
            )
        else:
            filters.append(
                f"{''.join(bgm_labels)}amix=inputs={len(bgm_labels)}:normalize=0,"
                f"atrim=0:{total_s:.3f},volume='{bgm_expr}':eval=frame{eq_part}[bgm]"
            )
        mix_buses.append("[bgm]")

    sfx_dir = Path(cfg.get("sfx_dir") or (Path(__file__).resolve().parent / "sfx_clean"))
    sfx_events = list(cfg.get("sfx_events") or [])
    base_sfx_idx = 1 + len(bgm_tracks)
    for idx, ev in enumerate(sfx_events):
        in_idx = base_sfx_idx + idx
        ms = max(0, round(float(ev["frame"]) * 1000.0 / fps))
        vol = float(ev.get("volume", 0.18))
        lp = ev.get("lowpass_hz")
        inputs += ["-i", str((sfx_dir / str(ev["file"])).resolve())]
        lp_str = f",lowpass=f={int(lp)}" if lp else ""
        lbl = f"s{idx}"
        filters.append(
            f"[{in_idx}:a]aresample=48000,aformat=channel_layouts=stereo{lp_str},"
            f"volume={vol},adelay={ms}|{ms}[{lbl}]"
        )
        mix_buses.append(f"[{lbl}]")

    target_lufs = float(cfg.get("target_lufs", -14.0))
    target_tp = float(cfg.get("target_tp", -1.7))
    target_lra = float(cfg.get("target_lra", 11.0))
    ln_stage = (
        loudnorm_filter
        if loudnorm_filter is not None
        else f"loudnorm=I={target_lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f},aresample=48000"
    )
    filters.append(
        f"{''.join(mix_buses)}amix=inputs={len(mix_buses)}:normalize=0,"
        f"apad=whole_dur={total_s:.3f},atrim=0:{total_s:.3f},{ln_stage}[out]"
    )
    return inputs, filters, pts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Mix voice, smooth-ramped EQ BGM (sparse or continuous), and dry low-pass SFX into broadcast master."
    )
    ap.add_argument("--timeline", required=True, help="Timeline JSON path.")
    ap.add_argument("--voice", required=True, help="Stitched voice WAV path.")
    ap.add_argument("--config", required=True, help="Mix configuration JSON path.")
    ap.add_argument("--out", required=True, help="Output master MP3/WAV path.")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable path (default: ffmpeg).")
    args = ap.parse_args(argv)

    tl = json.loads(Path(args.timeline).read_text(encoding="utf-8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    total_s = float(tl["totalSeconds"])
    voice_path = Path(args.voice).resolve()

    target_lufs = float(cfg.get("target_lufs", -14.0))
    target_tp = float(cfg.get("target_tp", -1.7))
    target_lra = float(cfg.get("target_lra", 11.0))
    two_pass = bool(cfg.get("loudnorm_two_pass", True))

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fc_pass1 = out_path.with_suffix(".pass1.fc.txt")
    fc_pass2 = out_path.with_suffix(".fc.txt")

    measured: dict[str, float] | None = None
    pts: list[tuple[float, float]] = []
    try:
        if two_pass:
            p1_filter = f"loudnorm=I={target_lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}:print_format=json"
            p1_inputs, p1_filters, pts = build_mix_filter_graph(tl, cfg, voice_path, loudnorm_filter=p1_filter)
            fc_pass1.write_text(";\n".join(p1_filters), encoding="utf-8")
            p1_proc = subprocess.run(
                [
                    args.ffmpeg,
                    "-hide_banner",
                    "-v",
                    "info",
                    *p1_inputs,
                    "-filter_complex_script",
                    str(fc_pass1),
                    "-map",
                    "[out]",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            measured = parse_loudnorm_pass1_json(p1_proc.stderr)

        final_ln = (
            build_loudnorm_pass2_filter(
                measured,
                target_lufs=target_lufs,
                target_tp=target_tp,
                target_lra=target_lra,
            )
            if measured is not None
            else f"loudnorm=I={target_lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f},aresample=48000"
        )
        inputs, filters, pts = build_mix_filter_graph(tl, cfg, voice_path, loudnorm_filter=final_ln)
        fc_pass2.write_text(";\n".join(filters), encoding="utf-8")

        codec_args = (
            ["-c:a", "libmp3lame", "-b:a", "256k"]
            if out_path.suffix.lower() == ".mp3"
            else ["-c:a", "pcm_s16le"]
        )
        subprocess.run(
            [
                args.ffmpeg,
                "-y",
                "-v",
                "error",
                *inputs,
                "-filter_complex_script",
                str(fc_pass2),
                "-map",
                "[out]",
                *codec_args,
                "-ar",
                "48000",
                "-ac",
                "2",
                str(out_path),
            ],
            check=True,
        )
    finally:
        fc_pass1.unlink(missing_ok=True)
        fc_pass2.unlink(missing_ok=True)

    metrics = measure_envelope_metrics(pts, tl)
    ln_mode = "2-pass linear" if measured is not None else "1-pass"
    print(
        f"Master audio ready: {out_path} ({out_path.stat().st_size // 1024} KB, {total_s:.2f}s) | "
        f"loudnorm={ln_mode} ({target_lufs:.1f} LUFS / {target_tp:.1f} dBTP) | "
        f"bgm_cov={metrics['coverage_ratio'] * 100:.1f}%"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
