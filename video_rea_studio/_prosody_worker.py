"""Isolated prosody worker executed inside the rea-video Python runtime.

Imports `rea_video.prosody.measure` directly without copying upstream source code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    """Measure per-line speaking rate, pitch movement, and loudness via rea_video.prosody."""
    parser = argparse.ArgumentParser(description="Run rea_video.prosody.measure on Whisper lines.")
    parser.add_argument("--lines-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocals-wav", type=Path, default=None)
    args = parser.parse_args(argv)

    from rea_video import prosody
    from rea_video.media import extract_audio

    lines: list[dict[str, Any]] = json.loads(args.lines_json.read_text(encoding="utf-8"))
    has_vocals = bool(args.vocals_wav and args.vocals_wav.is_file())

    audio_16k = None
    pitch_measured = False
    warning: str | None = None
    if has_vocals and args.vocals_wav is not None:
        audio_16k = extract_audio(args.vocals_wav, 16000)
        pitch_measured = audio_16k is not None
        if not pitch_measured:
            warning = "vocals.wav 解码失败，无法测量音调起伏，仅保留语速与停顿。"
    else:
        warning = "没有分离人声，音调不可信（仅计算语速与句前停顿）。"

    measured = prosody.measure(audio_16k, 16000, lines, pitch=pitch_measured)
    enriched: list[dict[str, Any]] = []
    for ln, m in zip(lines, measured):
        row = {
            "start": round(float(ln.get("start") or 0.0), 3),
            "end": round(float(ln.get("end") or 0.0), 3),
            "text": str(ln.get("text") or "").strip(),
            "prosody": dict(m) if isinstance(m, dict) else {},
        }
        enriched.append(row)

    payload = {
        "ok": True,
        "engine": "rea_video.prosody.measure",
        "source": "vocals_stem" if pitch_measured else "mix_no_stems",
        "pitch_measured": pitch_measured,
        "warning": warning,
        "lines": enriched,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
