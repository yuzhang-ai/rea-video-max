"""Prosody runner reusing rea_video.prosody.measure on Studio Whisper segments."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from video_rea_studio.config import Toolchain
from video_rea_studio.ocr_runner import _resolve_rea_python


def attach_exact_pauses(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute exact tool-measured pre-line pause (`start - prev_end`) for every line."""
    out: list[dict[str, Any]] = []
    prev_end: float | None = None
    for raw in lines:
        row = dict(raw)
        a = float(row.get("start") or 0.0)
        z = float(row.get("end") or a)
        if prev_end is None:
            pause_s: float | None = None
        else:
            pause_s = round(max(0.0, a - prev_end), 2)
        row["pause_before_s"] = pause_s
        prev_end = max(prev_end, z) if prev_end is not None else z
        out.append(row)
    return out


def load_whisper_lines(run_dir: Path) -> list[dict[str, Any]]:
    """Load timestamped Whisper lines from speech/segments.jsonl or asset_pack.json."""
    seg_path = run_dir / "speech" / "segments.jsonl"
    lines: list[dict[str, Any]] = []
    if seg_path.is_file():
        for raw_line in seg_path.read_text(encoding="utf-8").splitlines():
            s = raw_line.strip()
            if not s:
                continue
            item = json.loads(s)
            txt = str(item.get("text") or "").strip()
            if txt:
                lines.append(
                    {
                        "start": float(item.get("start") or 0.0),
                        "end": float(item.get("end") or 0.0),
                        "text": txt,
                    }
                )
        return lines

    pack_path = run_dir / "asset_pack.json"
    if pack_path.is_file():
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        for item in (pack.get("copywriting_pack") or {}).get("timestamped_lines") or []:
            txt = str(item.get("text") or "").strip()
            if txt:
                lines.append(
                    {
                        "start": float(item.get("start") or 0.0),
                        "end": float(item.get("end") or 0.0),
                        "text": txt,
                    }
                )
    return lines


def run_prosody_measure(
    run_dir: Path,
    toolchain: Toolchain,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Measure speech rate, pauses, and vocal pitch by importing rea_video.prosody.measure."""
    cache_path = run_dir / "speech" / "prosody.json"
    vocals_wav = run_dir / "rea" / "stems" / "vocals.wav"
    has_vocals = vocals_wav.is_file()

    if cache_path.is_file() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        # Recompute if vocals.wav appeared after an earlier non-stem run.
        if bool(cached.get("pitch_measured")) == has_vocals or not has_vocals:
            cached["lines"] = attach_exact_pauses(list(cached.get("lines") or []))
            return cached

    lines = load_whisper_lines(run_dir)
    if not lines:
        payload: dict[str, Any] = {
            "ok": True,
            "engine": "rea_video.prosody.measure",
            "source": "no_speech",
            "pitch_measured": False,
            "warning": "本片无口播台词，跳过说话节奏测量。",
            "lines": [],
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return payload

    py_cmd = _resolve_rea_python(toolchain)
    worker = Path(__file__).with_name("_prosody_worker.py")
    with tempfile.TemporaryDirectory(prefix="vrs_prosody_") as tmp:
        lines_path = Path(tmp) / "lines.json"
        lines_path.write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
        cmd = [
            *py_cmd,
            str(worker),
            "--lines-json",
            str(lines_path),
            "--out",
            str(cache_path),
        ]
        if has_vocals:
            cmd.extend(["--vocals-wav", str(vocals_wav)])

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
        if res.returncode != 0 or not cache_path.is_file():
            tail = (res.stderr or res.stdout or "").strip().splitlines()[-8:]
            raise RuntimeError("Prosody worker failed: " + (" | ".join(tail) or "unknown error"))

    data = json.loads(cache_path.read_text(encoding="utf-8"))
    data["lines"] = attach_exact_pauses(list(data.get("lines") or []))
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data
