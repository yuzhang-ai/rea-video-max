"""Unit tests for `audio_gate.py`, `build_timeline.py`, `build_master_audio.py`, and JS studio kit scripts."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from video_rea_studio.audio_gate import (
    check_bgm_ramps,
    check_ending_pure_voice,
    check_sfx_spectral_flatness,
    run_audio_gate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(rel_path: str, mod_name: str) -> ModuleType:
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_sample_timeline(*, fps: int = 30, n_acts: int = 3, lines_per_act: int = 6) -> dict[str, Any]:
    """Create a realistic multi-act timeline (~90s) for sparse BGM & ending tests."""
    t = 0.20
    lines: list[dict[str, Any]] = []
    shots: list[dict[str, Any]] = []
    acts: list[dict[str, Any]] = []
    line_i = 1
    for act in range(1, n_acts + 1):
        act_start_f = round(t * fps) if act > 1 else 0
        for s_idx in range(lines_per_act):
            shot_id = f"{act}-{s_idx + 1}"
            s_start_f = round(t * fps) if not (act == 1 and s_idx == 0) else 0
            # Insert an intentional 1.4s breath gap mid-act so sparse swell/duck ramps are exercised
            if s_idx == 3:
                t += 1.4
            dur = 3.2
            ls = round(t, 3)
            le = round(t + dur, 3)
            lines.append(
                {
                    "i": line_i,
                    "shot": shot_id,
                    "act": act,
                    "sub": f"第{line_i}句测试文案用于验证音频包络。",
                    "start": ls,
                    "end": le,
                    "startFrame": round(ls * fps),
                    "endFrame": round(le * fps),
                }
            )
            t += dur + 0.35
            shots.append(
                {
                    "shot": shot_id,
                    "act": act,
                    "startFrame": s_start_f,
                    "endFrame": round(t * fps),
                    "durationFrames": max(1, round(t * fps) - s_start_f),
                    "lineIndices": [line_i],
                }
            )
            line_i += 1
        acts.append(
            {
                "act": act,
                "startFrame": act_start_f,
                "endFrame": round(t * fps),
                "durationFrames": max(1, round(t * fps) - act_start_f),
            }
        )
    total_s = round(t + 2.0, 3)
    shots[-1]["endFrame"] = round(total_s * fps)
    acts[-1]["endFrame"] = round(total_s * fps)
    return {
        "version": "test_v1",
        "fps": fps,
        "audioReady": True,
        "totalSeconds": total_s,
        "totalFrames": round(total_s * fps),
        "acts": acts,
        "shots": shots,
        "gaps": [],
        "lines": lines,
        "subtitleCues": [],
    }


def test_audio_gate_b3_bgm_ramps_catches_steps_and_passes_smooth() -> None:
    master_mod = _load_script_module("studio_kit/audio/build_master_audio.py", "build_master_audio_b3")

    # 1. Abrupt if(between(...)) hard step MUST fail B3
    hard_expr = "if(between(t,5.0,15.0),0.20,0.04)"
    res_hard = check_bgm_ramps(hard_expr, total_seconds=20.0, fps=30.0)
    assert res_hard["source_tag"] == "工具测量"
    assert res_hard["passed"] is False
    assert res_hard["step_jump_count"] >= 2
    assert "if(between(...))" in res_hard["hard_step_patterns"]

    # 2. Envelope points with a zero-time cliff MUST fail B3
    cliff_pts = [(0.0, 0.05), (5.0, 0.05), (5.0, 0.25), (10.0, 0.25)]
    res_cliff = check_bgm_ramps(cliff_pts, total_seconds=10.0, fps=30.0)
    assert res_cliff["passed"] is False
    assert res_cliff["step_jump_count"] >= 1

    # 3. Smooth piecewise-linear ramp (inside filter_complex graph) MUST pass B3
    smooth_pts = [
        (0.0, 0.0),
        (2.0, 0.0),
        (3.0, 0.14),
        (10.0, 0.14),
        (10.5, 0.22),
        (12.0, 0.22),
        (12.5, 0.14),
        (17.0, 0.14),
        (18.5, 0.0),
        (20.0, 0.0),
    ]
    expr = master_mod.build_piecewise_expr(smooth_pts)
    fake_fc = f"[b0]atrim=0:20.000,volume='{expr}':eval=frame,equalizer=f=1500:t=o:w=3:g=-6[bgm]"
    res_smooth = check_bgm_ramps(fake_fc, total_seconds=20.0, fps=30.0)
    assert res_smooth["passed"] is True
    assert res_smooth["step_jump_count"] == 0
    assert res_smooth["hard_step_patterns"] == []


def test_audio_gate_b4_sfx_flatness_synthetic_and_real_clean_library(tmp_path: Path) -> None:
    sr = 48000
    rng = np.random.default_rng(12345)

    # 1. Synthetic 200ms white-noise hiss WAV -> MUST fail B4
    white_noise = rng.uniform(-0.6, 0.6, size=int(sr * 0.20))
    noise_wav = _write_pcm16_wav(tmp_path / "hiss_white_noise.wav", white_noise, sr=sr)
    res_noise = check_sfx_spectral_flatness([noise_wav])
    assert res_noise["source_tag"] == "工具测量"
    assert res_noise["passed"] is False
    assert res_noise["flagged_count"] == 1
    assert res_noise["flagged_files"] == ["hiss_white_noise.wav"]
    assert res_noise["items"][0]["spectral_flatness"] > 0.04
    assert res_noise["items"][0]["hf_energy_ratio_gt_4khz"] > 0.35

    # 2. Synthetic clean low-frequency wood-tap sine-decay WAV (260Hz damped sine, 120ms) -> MUST pass B4
    t = np.arange(int(sr * 0.12), dtype=np.float64) / sr
    wood_tap = 0.7 * np.sin(2.0 * math.pi * 260.0 * t) * np.exp(-t * 28.0)
    tap_wav = _write_pcm16_wav(tmp_path / "clean_wood_tap.wav", wood_tap, sr=sr)
    res_tap = check_sfx_spectral_flatness([tap_wav])
    assert res_tap["passed"] is True
    assert res_tap["flagged_count"] == 0
    assert res_tap["items"][0]["spectral_flatness"] < 0.04
    assert res_tap["items"][0]["hf_energy_ratio_gt_4khz"] < 0.05

    # 3. Real studio_kit/audio/sfx_clean/*.wav whitelist -> ALL MUST pass B4
    clean_dir = REPO_ROOT / "studio_kit" / "audio" / "sfx_clean"
    real_wavs = sorted(clean_dir.glob("*.wav"))
    assert len(real_wavs) >= 5
    res_real = check_sfx_spectral_flatness(real_wavs)
    assert res_real["total_checked"] == len(real_wavs)
    assert res_real["passed"] is True, res_real["items"]
    assert res_real["flagged_count"] == 0


def test_audio_gate_ending_pure_voice_and_unified_run_audio_gate(tmp_path: Path) -> None:
    sr = 48000
    total_s = 12.0
    tl: dict[str, Any] = {
        "fps": 30,
        "totalSeconds": total_s,
        "lines": [
            {"i": 1, "start": 1.0, "end": 4.0, "startFrame": 30, "endFrame": 120},
            {"i": 2, "start": 4.5, "end": 7.0, "startFrame": 135, "endFrame": 210},
            {"i": 3, "start": 7.6, "end": 9.8, "startFrame": 228, "endFrame": 294},
        ],
    }

    t = np.arange(int(sr * total_s), dtype=np.float64) / sr
    voice = np.zeros_like(t)
    for ln in tl["lines"]:
        mask = (t >= ln["start"]) & (t <= ln["end"])
        voice[mask] = 0.25 * np.sin(2.0 * math.pi * 220.0 * t[mask])

    clean_wav = _write_pcm16_wav(tmp_path / "ending_clean.wav", voice, sr=sr)
    res_clean = check_ending_pure_voice(clean_wav, tl, max_gap_dbfs=-50.0)
    assert res_clean["passed"] is True
    assert res_clean["gap_before_last_line_dbfs"] is not None
    assert res_clean["gap_before_last_line_dbfs"] <= -50.0
    assert res_clean["trailing_tail_dbfs"] is not None
    assert res_clean["trailing_tail_dbfs"] <= -50.0
    assert res_clean["last_line_voice_dbfs"] is not None
    assert res_clean["last_line_voice_dbfs"] > -20.0

    # Add lingering -20 dBFS BGM hum across the entire ending -> MUST fail
    dirty = voice + 0.10 * np.sin(2.0 * math.pi * 330.0 * t)
    dirty_wav = _write_pcm16_wav(tmp_path / "ending_dirty.wav", dirty, sr=sr)
    res_dirty = check_ending_pure_voice(dirty_wav, tl, max_gap_dbfs=-50.0)
    assert res_dirty["passed"] is False
    assert len(res_dirty["reasons"]) >= 2

    # Unified run_audio_gate passing all 3 checks
    smooth_env = [(0.0, 0.0), (1.0, 0.14), (4.5, 0.14), (6.5, 0.0), (12.0, 0.0)]
    clean_sfx = sorted((REPO_ROOT / "studio_kit" / "audio" / "sfx_clean").glob("*.wav"))
    gate_ok = run_audio_gate(
        mix_script_or_envelope=smooth_env,
        sfx_paths=clean_sfx,
        audio_or_video_path=clean_wav,
        timeline=tl,
    )
    assert gate_ok["source_tag"] == "工具测量"
    assert gate_ok["all_passed"] is True
    assert gate_ok["checks_run"] == 3
    assert gate_ok["failed_checks"] == []

    # Unified run_audio_gate failing when hard step + dirty ending are present
    gate_fail = run_audio_gate(
        mix_script_or_envelope="if(between(t,2,6),0.2,0.02)",
        sfx_paths=clean_sfx,
        audio_or_video_path=dirty_wav,
        timeline=tl,
    )
    assert gate_fail["all_passed"] is False
    assert "b3_bgm_ramps" in gate_fail["failed_checks"]
    assert "ending_pure_voice" in gate_fail["failed_checks"]


def test_build_master_audio_sparse_bgm_envelope_and_two_pass_loudnorm(tmp_path: Path) -> None:
    master_mod = _load_script_module("studio_kit/audio/build_master_audio.py", "build_master_audio_test")
    tl = _make_sample_timeline(fps=30, n_acts=3, lines_per_act=6)

    # 1. Auto sparse mode: 33-37% coverage, 13-20 dB vocal ducking, zero B3 steps, pure-voice ending
    cfg_sparse: dict[str, Any] = {
        "coverage_mode": "sparse",
        "target_coverage": 0.35,
        "sparse_duck_db": -16.5,
        "sparse_peak_db": -11.5,
    }
    pts_sparse = master_mod.resolve_bgm_envelope(tl, cfg_sparse)
    metrics = master_mod.measure_envelope_metrics(pts_sparse, tl)
    assert 0.33 <= metrics["coverage_ratio"] <= 0.37, metrics
    assert metrics["vocal_duck_db_median"] is not None
    assert 13.0 <= metrics["vocal_duck_db_median"] <= 20.0, metrics
    assert metrics["ending_last_line_max_gain"] < 0.003

    expr_sparse = master_mod.build_piecewise_expr(pts_sparse)
    b3_pts = check_bgm_ramps(pts_sparse, total_seconds=tl["totalSeconds"], fps=30.0)
    b3_expr_30 = check_bgm_ramps(expr_sparse, total_seconds=tl["totalSeconds"], fps=30.0)
    b3_expr_25 = check_bgm_ramps(expr_sparse, total_seconds=tl["totalSeconds"], fps=25.0)
    assert b3_pts["passed"] is True, b3_pts
    assert b3_expr_30["passed"] is True, b3_expr_30
    assert b3_expr_25["passed"] is True, b3_expr_25

    # 2. Explicit bgm_segments mode: verifies exact duck/peak levels & gap swell + smooth ramps
    cfg_explicit: dict[str, Any] = {
        "bgm_segments": [
            {"start_s": 5.0, "end_s": 22.0, "duck_db": -18.0, "peak_db": -12.0},
            {"start_s": 40.0, "end_s": 52.0, "duck_db": -15.0, "peak_db": -10.5},
        ]
    }
    pts_exp = master_mod.resolve_bgm_envelope(tl, cfg_explicit)
    assert master_mod.evaluate_piecewise_pts(pts_exp, 2.0) == 0.0
    assert master_mod.evaluate_piecewise_pts(pts_exp, 30.0) == 0.0
    assert master_mod.evaluate_piecewise_pts(pts_exp, tl["lines"][-1]["start"] + 0.5) == 0.0
    b3_exp = check_bgm_ramps(master_mod.build_piecewise_expr(pts_exp), total_seconds=tl["totalSeconds"], fps=30.0)
    assert b3_exp["passed"] is True, b3_exp

    # 3. Backward compatibility: explicit bgm_envelope_pts & default continuous mode
    pts_manual = master_mod.resolve_bgm_envelope(tl, {"bgm_envelope_pts": [[0.0, 0.0], [2.0, 0.08], [10.0, 0.0]]})
    assert pts_manual == [(0.0, 0.0), (2.0, 0.08), (10.0, 0.0)]
    pts_cont = master_mod.resolve_bgm_envelope(tl, {})
    assert check_bgm_ramps(pts_cont, total_seconds=tl["totalSeconds"], fps=30.0)["passed"] is True

    # 4. 2-pass loudnorm parser & pass-2 filter builder targeting -14.0 LUFS / -1.7 dBTP
    sample_stderr = """
[Parsed_loudnorm_7 @ 0x1]
{
  "input_i" : "-18.42",
  "input_tp" : "-3.15",
  "input_lra" : "6.20",
  "input_thresh" : "-28.90",
  "output_i" : "-14.01",
  "output_tp" : "-1.70",
  "output_lra" : "5.80",
  "output_thresh" : "-24.50",
  "normalization_type" : "dynamic",
  "target_offset" : "0.12"
}
"""
    parsed = master_mod.parse_loudnorm_pass1_json(sample_stderr)
    assert parsed is not None
    assert parsed["input_i"] == -18.42
    assert parsed["input_tp"] == -3.15
    p2 = master_mod.build_loudnorm_pass2_filter(parsed, target_lufs=-14.0, target_tp=-1.7, target_lra=11.0)
    assert "I=-14.0:TP=-1.7:LRA=11.0" in p2
    assert "measured_I=-18.42:measured_TP=-3.15:measured_LRA=6.20:measured_thresh=-28.90:offset=0.12:linear=true" in p2
    assert master_mod.parse_loudnorm_pass1_json('{"input_i": "-inf", "input_tp": "-inf"}') is None

    # 5. Filter graph input indexing (voice=0, bgm0=1, bgm1=2, sfx0=3)
    dummy_voice = tmp_path / "voice.wav"
    dummy_bgm1 = tmp_path / "bgm1.mp3"
    dummy_bgm2 = tmp_path / "bgm2.mp3"
    dummy_voice.write_bytes(b"")
    dummy_bgm1.write_bytes(b"")
    dummy_bgm2.write_bytes(b"")
    mix_cfg = {
        "coverage_mode": "sparse",
        "bgm_tracks": [
            {"path": str(dummy_bgm1), "start_s": 0.0, "end_s": 40.0},
            {"path": str(dummy_bgm2), "start_s": 40.0, "end_s": tl["totalSeconds"]},
        ],
        "sfx_events": [{"frame": 60, "file": "wood_tap.wav", "volume": 0.18, "lowpass_hz": 1200}],
    }
    _inputs, filters, _pts = master_mod.build_mix_filter_graph(tl, mix_cfg, dummy_voice, loudnorm_filter=p2)
    joined = ";\n".join(filters)
    assert "[1:a]" in joined
    assert "[2:a]" in joined
    assert "[3:a]" in joined
    assert "[bgm]" in joined
    assert "linear=true" in joined


def test_build_timeline_30fps_default_and_word_align_json(tmp_path: Path) -> None:
    tl_mod = _load_script_module("studio_kit/audio/build_timeline.py", "build_timeline_test")

    # 1. Default CLI --fps is 30 and --word-align defaults to "none"
    parser = tl_mod.build_parser()
    ns = parser.parse_args(["--meta", "m.json", "--out-json", "out.json", "--provisional"])
    assert ns.fps == 30
    assert ns.word_align == "none"

    meta = {
        "version": "kit_v2_test",
        "lead": 0.20,
        "gap": 0.30,
        "tail": 1.50,
        "lines": [
            {"shot": "1-1", "act": 1, "sub": "AI直接编辑神经网络权重。"},
            {"shot": "1-2", "act": 1, "sub": "全程没有梯度下降也没有训练。"},
        ],
    }
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    # 2. Default mode (--word-align none) is backward compatible and 30fps
    out_plain = tmp_path / "timeline_plain.json"
    tl_mod.main(["--meta", str(meta_path), "--out-json", str(out_plain), "--provisional"])
    plain_tl = json.loads(out_plain.read_text(encoding="utf-8"))
    assert plain_tl["fps"] == 30
    assert len(plain_tl["lines"]) == 2
    assert "words" not in plain_tl["lines"][0]
    assert plain_tl["lines"][0]["start"] == 0.2
    assert plain_tl["lines"][0]["startFrame"] == 6

    # 3. Explicit --fps 60 still works
    tl_60 = tl_mod.build_timeline_data(meta, fps=60, provisional=True)
    assert tl_60["fps"] == 60
    assert tl_60["lines"][0]["startFrame"] == 12

    # 4. --word-align json:<path> with line-relative timestamps maps accurately onto master timeline
    l1_start = plain_tl["lines"][0]["start"]
    l2_start = plain_tl["lines"][1]["start"]
    words_line_rel = {
        "timebase": "line_relative",
        "1": [
            {"word": "AI", "start": 0.0, "end": 0.25},
            {"word": "权重", "start": 0.90, "end": 1.30},
        ],
        "2": [
            {"word": "没有梯度下降", "start": 0.30, "end": 1.10},
        ],
    }
    words_json = tmp_path / "words_rel.json"
    words_json.write_text(json.dumps(words_line_rel, ensure_ascii=False), encoding="utf-8")

    out_aligned = tmp_path / "timeline_aligned.json"
    tl_mod.main(
        [
            "--meta",
            str(meta_path),
            "--out-json",
            str(out_aligned),
            "--provisional",
            "--word-align",
            f"json:{words_json}",
        ]
    )
    aligned_tl = json.loads(out_aligned.read_text(encoding="utf-8"))
    assert aligned_tl["fps"] == 30
    l1_words = aligned_tl["lines"][0]["words"]
    assert len(l1_words) == 2
    assert l1_words[0]["word"] == "AI"
    assert l1_words[0]["startSec"] == round(l1_start + 0.0, 3)
    assert l1_words[0]["endSec"] == round(l1_start + 0.25, 3)
    assert l1_words[0]["startFrame"] == round(l1_start * 30)
    assert l1_words[0]["endFrame"] == round((l1_start + 0.25) * 30)

    l2_words = aligned_tl["lines"][1]["words"]
    assert len(l2_words) == 1
    assert l2_words[0]["word"] == "没有梯度下降"
    assert l2_words[0]["startSec"] == round(l2_start + 0.30, 3)
    assert l2_words[0]["startFrame"] == round((l2_start + 0.30) * 30)

    # 5. Master-timeline flat word list JSON maps words by midpoint into owning lines
    master_words_json = tmp_path / "words_master.json"
    master_words_json.write_text(
        json.dumps(
            {
                "words": [
                    {"word": "编辑", "startSec": round(l1_start + 0.4, 3), "endSec": round(l1_start + 0.8, 3)},
                    {"word": "训练", "startSec": round(l2_start + 1.2, 3), "endSec": round(l2_start + 1.6, 3)},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tl_master = tl_mod.build_timeline_data(
        meta,
        provisional=True,
        word_align=f"json:{master_words_json}",
    )
    assert [w["word"] for w in tl_master["lines"][0]["words"]] == ["编辑"]
    assert [w["word"] for w in tl_master["lines"][1]["words"]] == ["训练"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_mjs_scripts_syntax_and_render_cached_dry_run(tmp_path: Path) -> None:
    capture_mjs = REPO_ROOT / "studio_kit" / "capture" / "capture_web.mjs"
    render_mjs = REPO_ROOT / "studio_kit" / "render" / "render_cached.mjs"

    for script in (capture_mjs, render_mjs):
        proc = subprocess.run(["node", "--check", str(script)], check=False, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    # Verify render_cached.mjs --dry-run shot plan, heavyOptics -> concurrency=1, --proxy profile, deterministic hash
    entry_src = tmp_path / "src"
    entry_src.mkdir()
    entry_file = entry_src / "index.ts"
    entry_file.write_text("export const demo = 1;\n", encoding="utf-8")

    shots_file = tmp_path / "shots.json"
    shots_file.write_text(
        json.dumps(
            [
                {"id": "S01_intro", "startFrame": 0, "endFrame": 89},
                {"id": "S02_optics", "startFrame": 90, "endFrame": 149, "heavyOptics": True, "props": {"zoom": 4}},
            ]
        ),
        encoding="utf-8",
    )
    out_mp4 = tmp_path / "out" / "demo.mp4"
    cache_dir = tmp_path / "cache"

    res1 = subprocess.run(
        [
            "node",
            str(render_mjs),
            "--entry",
            str(entry_file),
            "--comp",
            "DemoComp",
            "--shots",
            str(shots_file),
            "--out",
            str(out_mp4),
            "--cache-dir",
            str(cache_dir),
            "--concurrency",
            "4",
            "--proxy",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan1 = json.loads(res1.stdout)
    assert plan1["dryRun"] is True
    assert plan1["renderProfile"]["proxy"] is True
    assert plan1["renderProfile"]["imageFormat"] == "jpeg"
    assert plan1["renderProfile"]["targetHeight"] == 720
    assert plan1["plan"][0]["concurrency"] == 4
    assert plan1["plan"][1]["heavyOptics"] is True
    assert plan1["plan"][1]["concurrency"] == 1
    assert plan1["plan"][0]["cacheHit"] is False

    # Simulate cache hit by populating the expected <id>_<hash>.mp4 file
    Path(plan1["plan"][1]["cacheFile"]).write_bytes(b"fake-cached-mp4")
    res2 = subprocess.run(
        [
            "node",
            str(render_mjs),
            "--entry",
            str(entry_file),
            "--comp",
            "DemoComp",
            "--shots",
            str(shots_file),
            "--out",
            str(out_mp4),
            "--cache-dir",
            str(cache_dir),
            "--concurrency",
            "4",
            "--proxy",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan2 = json.loads(res2.stdout)
    assert plan2["plan"][1]["hash"] == plan1["plan"][1]["hash"]
    assert plan2["plan"][1]["cacheHit"] is True
