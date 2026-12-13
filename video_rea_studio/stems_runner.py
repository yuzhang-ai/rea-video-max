"""Fast 2-stem (vocals + BGM) orchestrator reusing rea_video.stems MDX-Net without BandIt v2."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from video_rea_studio.config import Toolchain
from video_rea_studio.ocr_runner import _resolve_rea_python


def run_fast_stems(
    video_path: Path,
    rea_dir: Path,
    toolchain: Toolchain,
    *,
    batch: int = 1,
) -> dict[str, Any]:
    """Run UVR MDX-Net vocals/BGM separation inside rea-video runtime, skipping BandIt v2 SFX separation."""
    py_cmd = _resolve_rea_python(toolchain)
    worker = Path(__file__).with_name("_stems_worker.py")
    rea_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vrs_stems_") as tmp:
        out_json = Path(tmp) / "fast_stems.json"
        cmd = [
            *py_cmd,
            str(worker),
            str(video_path),
            "--rea-dir",
            str(rea_dir),
            "--out",
            str(out_json),
            "--batch",
            str(batch),
        ]
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["REA_VIDEO_MODELS"] = str(toolchain.rea_models_dir)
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
            raise RuntimeError("Fast stems worker failed: " + (" | ".join(tail) or "unknown error"))
        return json.loads(out_json.read_text(encoding="utf-8"))


def merge_fast_stems_into_breakdown(
    breakdown: dict[str, Any],
    stems_info: dict[str, Any],
) -> dict[str, Any]:
    """Record fast 2-stem metadata cleanly into breakdown['stems'] without overwriting full-stem runs."""
    merged = dict(breakdown)
    if stems_info.get("ok"):
        merged["stems"] = {
            "ok": True,
            "mode": "fast",
            "model": stems_info.get("model"),
            "effects_skipped": True,
            "original": "original.wav",
            "vocals": "vocals.wav",
            "music": "music.wav",
            "level_db": dict(stems_info.get("level_db") or {}),
        }
    return merged
