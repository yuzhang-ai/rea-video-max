"""Local GPU-accelerated auditable ASR runner and shot alignment helpers."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from video_rea_studio.config import Toolchain
from video_rea_studio.ingest import verify_full_decode


@dataclass(frozen=True)
class AsrResult:
    """Auditable speech transcription output aligned to the video timeline."""

    speech_dir: Path
    wav_path: Path | None
    has_speech: bool
    transcript_text: str
    segments: list[dict[str, Any]]
    info: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize ASR metadata and segment counts for asset_pack.json."""
        return {
            "has_speech": self.has_speech,
            "speech_dir": str(self.speech_dir),
            "wav_path": str(self.wav_path) if self.wav_path else None,
            "transcript_text": self.transcript_text,
            "segments": self.segments,
            "info": self.info,
            "warnings": list(self.warnings),
        }


def write_empty_asr(speech_dir: Path, duration: float, reason: str) -> AsrResult:
    """Create valid empty 5-file ASR outputs for instrumental or silent videos."""
    speech_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "model": "none",
        "device": "none",
        "compute_type": "none",
        "requested_language": "auto",
        "detected_language": "none",
        "language_probability": 0.0,
        "audio_duration": round(duration, 3),
        "has_speech": False,
        "segment_count": 0,
        "filtered_hallucinations": 0,
        "covered_speech_seconds": 0.0,
        "speech_ratio": 0.0,
        "last_segment_end": 0.0,
        "char_count": 0,
        "chars_per_minute": 0.0,
        "truncated_suspected": False,
        "skip_reason": reason,
    }
    for name in ("transcript.txt", "transcript_timestamped.txt", "subtitles.srt", "segments.jsonl"):
        (speech_dir / name).write_text("", encoding="utf-8")
    (speech_dir / "asr_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return AsrResult(
        speech_dir=speech_dir,
        wav_path=None,
        has_speech=False,
        transcript_text="",
        segments=[],
        info=info,
        warnings=[reason] if "disabled" in reason.lower() or "not found" in reason.lower() else [],
    )


def extract_speech_wav(video_path: Path, wav_path: Path, ffmpeg: str = "ffmpeg") -> Path:
    """Extract a clean 16 kHz mono PCM WAV and verify full audio stream decoding."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    verify_full_decode(wav_path, ffmpeg, audio_only=True)
    return wav_path


DEFAULT_HOTWORDS: tuple[str, ...] = (
    "Claude",
    "Codex",
    "Gemini",
    "OpenAI",
    "DeepSeek",
    "Blender",
    "MCP",
    "Harness",
    "Agent",
    "Agents.md",
    "Skill",
    "Remotion",
    "沙箱",
)


def build_initial_prompt(hotwords: list[str] | tuple[str, ...] | None) -> str | None:
    """Build concise technical hotword prompt for faster-whisper."""
    cleaned = [w.strip() for w in (hotwords or []) if w.strip()]
    if not cleaned:
        return None
    return "词汇参考：" + "、".join(cleaned)


def build_hotwords_string(hotwords: list[str] | tuple[str, ...] | None) -> str | None:
    """Format space-separated hotwords string for faster-whisper native `hotwords` parameter."""
    cleaned = list(dict.fromkeys(w.strip() for w in (hotwords or []) if w.strip()))
    return " ".join(cleaned) if cleaned else None


def merge_hotwords(
    base: list[str] | tuple[str, ...] | None,
    extra: str | list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Merge base hotwords with per-video extra hotwords while preserving order and deduplicating."""
    items: list[str] = [w.strip() for w in (base or []) if w.strip()]
    if isinstance(extra, str):
        extra_list = [w.strip() for w in extra.replace("，", ",").split(",") if w.strip()]
    else:
        extra_list = [w.strip() for w in (extra or []) if w.strip()]
    seen_lower = {w.lower() for w in items}
    for w in extra_list:
        if w.lower() not in seen_lower:
            items.append(w)
            seen_lower.add(w.lower())
    return items


def run_local_asr(
    video_path: Path,
    work_dir: Path,
    toolchain: Toolchain,
    *,
    has_audio: bool,
    duration: float,
    asr_mode: str = "auto",
    model: str = "large-v3-turbo",
    language: str = "auto",
    device: str = "auto",
    offline: bool = False,
    hotwords: list[str] | tuple[str, ...] | None = DEFAULT_HOTWORDS,
) -> AsrResult:
    """Extract 16kHz audio and run isolated faster-whisper transcription."""
    speech_dir = work_dir / "speech"
    if not has_audio:
        return write_empty_asr(speech_dir, duration, "Video has no audio track.")
    if asr_mode == "off":
        return write_empty_asr(speech_dir, duration, "ASR explicitly disabled (--asr off).")
    if not toolchain.faster_whisper_python:
        return write_empty_asr(
            speech_dir,
            duration,
            "faster-whisper Python runtime not found; skipped local ASR.",
        )

    wav_path = speech_dir / "audio_16k.wav"
    extract_speech_wav(video_path, wav_path, toolchain.ffmpeg)

    worker_script = Path(__file__).with_name("_fw_worker.py")
    cmd = [
        toolchain.faster_whisper_python,
        str(worker_script),
        str(wav_path),
        "--output-dir",
        str(speech_dir),
        "--model",
        model,
        "--device",
        device,
        "--language",
        language,
    ]
    cleaned_hw = [w.strip() for w in (hotwords or []) if w.strip()]
    if cleaned_hw:
        cmd.extend(["--hotwords", ",".join(cleaned_hw)])
    if offline:
        cmd.append("--offline")

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    res = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "").strip().splitlines()[-8:]
        raise RuntimeError("faster-whisper worker failed: " + (" | ".join(err_tail) or "unknown error"))

    return load_asr_dir(speech_dir, wav_path=wav_path)


def load_asr_dir(speech_dir: Path, wav_path: Path | None = None) -> AsrResult:
    """Load the 5 auditable ASR artifacts from disk."""
    info_path = speech_dir / "asr_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    transcript_path = speech_dir / "transcript.txt"
    transcript_text = transcript_path.read_text(encoding="utf-8").strip() if transcript_path.is_file() else ""

    segments: list[dict[str, Any]] = []
    seg_path = speech_dir / "segments.jsonl"
    if seg_path.is_file():
        for line in seg_path.read_text(encoding="utf-8").splitlines():
            line_str = line.strip()
            if line_str:
                segments.append(json.loads(line_str))

    warnings: list[str] = []
    if info.get("fallback_note"):
        warnings.append(str(info["fallback_note"]))
    if info.get("truncated_suspected"):
        warnings.append(
            f"ASR stopped at {info.get('last_segment_end')}s on {info.get('audio_duration')}s audio; verify speech end."
        )

    return AsrResult(
        speech_dir=speech_dir,
        wav_path=wav_path if wav_path and wav_path.is_file() else None,
        has_speech=bool(info.get("has_speech", len(segments) > 0)),
        transcript_text=transcript_text,
        segments=segments,
        info=info,
        warnings=warnings,
    )


def align_asr_to_shots(
    segments: list[dict[str, Any]],
    shots: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Map ASR segments & word-level timestamps onto each shot by maximum time overlap."""
    shot_speech: dict[str, dict[str, Any]] = {
        str(s["id"]): {
            "spoken_lines": [],
            "spoken_text": "",
            "spoken_chars": 0,
            "spoken_seconds": 0.0,
            "spoken_wpm": 0.0,
            "words": [],
        }
        for s in shots
    }
    if not segments or not shots:
        return shot_speech

    for seg in segments:
        s0 = float(seg.get("start", 0.0))
        s1 = float(seg.get("end", 0.0))
        words = seg.get("words") or []

        if words:
            for w in words:
                w0 = float(w.get("start", s0))
                w1 = float(w.get("end", w0))
                w_mid = 0.5 * (w0 + w1)
                owner = _find_shot_by_time(shots, w_mid) or _find_shot_by_overlap(shots, w0, w1)
                if owner is not None:
                    shot_speech[str(owner["id"])]["words"].append(w)

        # Assign full phrase to the shot with greatest overlap, or carry overlapping slice.
        best_shot = _find_shot_by_overlap(shots, s0, s1)
        if best_shot is not None:
            sid = str(best_shot["id"])
            overlap = min(float(best_shot["end"]), s1) - max(float(best_shot["start"]), s0)
            shot_speech[sid]["spoken_lines"].append(
                {
                    "start": s0,
                    "end": s1,
                    "overlap_s": round(max(0.0, overlap), 3),
                    "text": str(seg.get("text") or "").strip(),
                }
            )

    for shot in shots:
        sid = str(shot["id"])
        entry = shot_speech[sid]
        dur = max(0.05, float(shot.get("duration") or (float(shot["end"]) - float(shot["start"]))))
        if entry["words"]:
            joined = "".join(str(w.get("word") or "") for w in entry["words"]).strip()
            entry["spoken_text"] = joined
            w_start = min(float(w["start"]) for w in entry["words"])
            w_end = max(float(w["end"]) for w in entry["words"])
            entry["spoken_seconds"] = round(max(0.0, min(float(shot["end"]), w_end) - max(float(shot["start"]), w_start)), 3)
        elif entry["spoken_lines"]:
            entry["spoken_text"] = " ".join(item["text"] for item in entry["spoken_lines"]).strip()
            entry["spoken_seconds"] = round(sum(float(item["overlap_s"]) for item in entry["spoken_lines"]), 3)

        chars = len(entry["spoken_text"].replace(" ", ""))
        entry["spoken_chars"] = chars
        entry["spoken_wpm"] = round(chars / (dur / 60.0), 1) if chars > 0 else 0.0

    return shot_speech


def _find_shot_by_time(shots: list[dict[str, Any]], t: float) -> dict[str, Any] | None:
    for shot in shots:
        if float(shot["start"]) <= t <= float(shot["end"]):
            return shot
    return None


def _find_shot_by_overlap(shots: list[dict[str, Any]], t0: float, t1: float) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_ov = 0.0
    for shot in shots:
        ov = min(float(shot["end"]), t1) - max(float(shot["start"]), t0)
        if ov > best_ov:
            best_ov = ov
            best = shot
    return best
