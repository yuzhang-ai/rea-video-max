"""Downsampled CPU RapidOCR orchestrator for long videos (>50s)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from video_rea_studio.config import Toolchain


def build_sampled_timestamps(
    duration: float,
    shots: list[dict[str, Any]],
    *,
    sample_fps: float = 0.5,
    min_gap_s: float = 0.8,
) -> list[float]:
    """Generate uniform timestamps (e.g. 0.5 fps) merged with post-cut shot anchors."""
    if duration <= 0.0:
        return []
    step = 1.0 / max(0.1, sample_fps)
    raw_times: list[float] = []
    t = 0.0
    while t < max(0.05, duration - 0.1):
        raw_times.append(round(t, 3))
        t += step

    for shot in shots:
        s0 = float(shot.get("start") or 0.0)
        s1 = float(shot.get("end") or s0)
        anchor = min(max(0.0, s1 - 0.05), s0 + 0.35)
        raw_times.append(round(anchor, 3))

    raw_times.sort()
    filtered: list[float] = []
    for ts in raw_times:
        if not filtered or (ts - filtered[-1]) >= min_gap_s:
            filtered.append(ts)
    return filtered


def _resolve_rea_python(toolchain: Toolchain) -> list[str]:
    cmd = toolchain.rea_video_cmd
    if len(cmd) >= 3 and cmd[1] == "-m":
        return [cmd[0]]
    exe = Path(cmd[0])
    # rea-video.exe sits next to python.exe in Scripts/ (Windows) or bin/ (POSIX).
    py_name = "python.exe" if os.name == "nt" else "python"
    cand = exe.with_name(py_name)
    if cand.is_file():
        return [str(cand)]
    return ["python"]


def run_sampled_ocr(
    video_path: Path,
    shots: list[dict[str, Any]],
    duration: float,
    out_dir: Path,
    toolchain: Toolchain,
    *,
    sample_fps: float = 0.5,
    ocr_lang: str = "zh",
) -> dict[str, Any]:
    """Run downsampled RapidOCR inside the rea-video environment and return packaging payload."""
    timestamps = build_sampled_timestamps(duration, shots, sample_fps=sample_fps)
    out_json = out_dir / "sampled_ocr.json"
    if not timestamps:
        return {
            "mode": "studio_sampled",
            "elapsed_seconds": 0.0,
            "timestamps_count": 0,
            "frames_ocr_ran": 0,
            "frames_reused": 0,
            "text_cues": [],
            "summary_zh": [],
        }

    py_cmd = _resolve_rea_python(toolchain)
    worker = Path(__file__).with_name("_ocr_worker.py")
    with tempfile.TemporaryDirectory(prefix="vrs_ocr_") as tmp:
        ts_path = Path(tmp) / "timestamps.json"
        sh_path = Path(tmp) / "shots.json"
        ts_path.write_text(json.dumps(timestamps), encoding="utf-8")
        sh_path.write_text(json.dumps(shots, ensure_ascii=False), encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["REA_VIDEO_MODELS"] = str(toolchain.rea_models_dir)
        cmd = [
            *py_cmd,
            str(worker),
            str(video_path),
            "--out",
            str(out_json),
            "--timestamps-json",
            str(ts_path),
            "--shots-json",
            str(sh_path),
            "--ocr-lang",
            ocr_lang,
        ]
        res = subprocess.run(
            cmd,
            check=False,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0 or not out_json.is_file():
            tail = (res.stderr or res.stdout or "").strip().splitlines()[-8:]
            raise RuntimeError("Sampled OCR worker failed: " + (" | ".join(tail) or "unknown error"))

    return json.loads(out_json.read_text(encoding="utf-8"))


def merge_sampled_ocr_into_breakdown(
    breakdown: dict[str, Any],
    sampled_payload: dict[str, Any],
) -> dict[str, Any]:
    """Inject sampled OCR cues cleanly into breakdown['packaging'] and per-shot text tracks."""
    merged = dict(breakdown)
    pkg = dict(merged.get("packaging") or {})
    cues = list(sampled_payload.get("text_cues") or [])
    existing = list(pkg.get("text_cues") or [])
    if cues and not existing:
        pkg["text_cues"] = cues
        pkg["ocr"] = {
            "mode": "studio_sampled",
            "frames_sampled": sampled_payload.get("timestamps_count", 0),
            "frames_ocr_ran": sampled_payload.get("frames_ocr_ran", 0),
            "frames_reused": sampled_payload.get("frames_reused", 0),
        }
        pkg["summary_zh"] = list(pkg.get("summary_zh") or []) + list(sampled_payload.get("summary_zh") or [])
        merged["packaging"] = pkg
        summ = dict(merged.get("summary") or {})
        summ["packaging"] = list(summ.get("packaging") or []) + list(sampled_payload.get("summary_zh") or [])
        merged["summary"] = summ

        # Attach non-subtitle texts onto shots so per-shot tables stay rich.
        shots = [dict(s) for s in (merged.get("shots") or [])]
        for s in shots:
            s_idx = int(s.get("index") or 0)
            s_cues = [c["text"] for c in cues if c.get("shot") == s_idx and c.get("kind") != "subtitle"]
            if s_cues:
                txt_block = dict(s.get("text") or {})
                tracks = list(txt_block.get("tracks") or [])
                tracks.append({"kind": "label", "band": "middle", "texts": s_cues})
                txt_block["tracks"] = tracks
                s["text"] = txt_block
        merged["shots"] = shots
    return merged
