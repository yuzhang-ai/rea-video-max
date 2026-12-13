"""Isolated fast stems worker executed inside the rea-video Python runtime.

Imports `rea_video.stems` directly to run UVR MDX-Net (vocals + BGM) while skipping BandIt v2 SFX separation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    """Separate stereo audio into original/vocals/music WAVs via rea_video.stems (fast 2-stem mode)."""
    parser = argparse.ArgumentParser(description="Fast vocals + BGM separation using rea_video.stems MDX-Net.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--rea-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args(argv)

    from rea_video.stems import MODEL_NAME, SR, _db, load_stereo, save_wav, separate

    t0 = time.monotonic()
    stems_dir = args.rea_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)

    mix = load_stereo(args.video)
    if mix is None or mix.shape[1] < SR // 2:
        payload: dict[str, Any] = {
            "ok": False,
            "mode": "fast",
            "effects_skipped": True,
            "reason": "no audio",
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0

    orig_p = stems_dir / "original.wav"
    voc_p = stems_dir / "vocals.wav"
    mus_p = stems_dir / "music.wav"
    save_wav(mix, orig_p)
    voc, inst = separate(mix, batch=max(1, int(args.batch)))
    save_wav(voc, voc_p)
    save_wav(inst, mus_p)

    payload = {
        "ok": True,
        "mode": "fast",
        "model": MODEL_NAME,
        "effects_skipped": True,
        "original": str(orig_p),
        "vocals": str(voc_p),
        "music": str(mus_p),
        "level_db": {
            "mix": round(float(_db(mix)), 1),
            "vocals": round(float(_db(voc)), 1),
            "music": round(float(_db(inst)), 1),
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
