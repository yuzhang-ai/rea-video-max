"""Standalone faster-whisper worker script executed inside the ASR Python environment.

Intentionally has zero package imports from ``video_rea_studio`` so it can run inside an
isolated ``faster-whisper`` virtualenv (e.g. cached CUDA venv) without extra installs.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any


def read_wav_duration(wav_path: Path) -> float:
    """Measure exact duration in seconds from a PCM WAV header."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return round(frames / float(rate), 3) if rate > 0 else 0.0


def format_srt_ts(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm."""
    ms_total = max(0, round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_line_ts(seconds: float) -> str:
    """Format seconds into readable MM:SS.cc timestamp."""
    secs = max(0.0, seconds)
    minutes = int(secs // 60)
    rem = secs - minutes * 60
    return f"{minutes:02d}:{rem:05.2f}"


def is_hallucinated_segment(seg: dict[str, Any]) -> bool:
    """Reject likely Whisper non-speech hallucinations (silence/BGM phantom phrases)."""
    text = str(seg.get("text") or "").strip()
    if not text:
        return True
    no_speech = float(seg.get("no_speech_prob") or 0.0)
    avg_logprob = float(seg.get("avg_logprob") or 0.0)
    comp_ratio = float(seg.get("compression_ratio") or 1.0)
    dur = float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))

    if comp_ratio > 2.6:
        return True
    if no_speech > 0.75 and avg_logprob < -0.95:
        return True
    if no_speech > 0.88:
        return True
    if avg_logprob < -1.45 and no_speech > 0.45:
        return True
    # Tiny phantom clicks like "." or single-symbol hallucination on music.
    cleaned = "".join(ch for ch in text if ch.isalnum())
    return bool(not cleaned and dur < 1.5)


def resolve_device_and_compute(requested_device: str, requested_compute: str | None) -> tuple[str, str]:
    """Select CUDA when ctranslate2 reports GPU devices, otherwise CPU int8."""
    device = requested_device
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except (ImportError, RuntimeError, OSError):
            device = "cpu"
    if requested_compute:
        return device, requested_compute
    return (device, "float16" if device == "cuda" else "int8")


def _load_whisper_model(model_name: str, device: str, compute_type: str, offline: bool) -> Any:
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=True)
    except Exception:
        if offline:
            raise
        return WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=False)


def _transcribe_with_model(
    model: Any,
    audio_path: Path,
    language: str | None,
    beam_size: int,
    min_silence_ms: int,
    speech_pad_ms: int,
    initial_prompt: str | None = None,
    hotwords: str | None = None,
) -> tuple[list[dict[str, Any]], Any]:
    kwargs: dict[str, Any] = {
        "language": language,
        "beam_size": beam_size,
        "condition_on_previous_text": False,
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {
            "threshold": 0.4,
            "min_silence_duration_ms": min_silence_ms,
            "speech_pad_ms": speech_pad_ms,
        },
    }
    if hotwords:
        kwargs["hotwords"] = hotwords
    elif initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    segments_iter, info = model.transcribe(str(audio_path), **kwargs)
    raw_segments: list[dict[str, Any]] = []
    for seg in segments_iter:
        words_out = [
            {
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "word": w.word,
                "probability": round(float(w.probability), 3),
            }
            for w in (seg.words or [])
        ]
        raw_segments.append(
            {
                "id": int(seg.id),
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg.text.strip(),
                "avg_logprob": round(float(seg.avg_logprob), 3),
                "no_speech_prob": round(float(seg.no_speech_prob), 3),
                "compression_ratio": round(float(seg.compression_ratio), 3),
                "words": words_out,
            }
        )
    return raw_segments, info


def _is_prompt_echo(seg: dict[str, Any], hotwords: list[str]) -> bool:
    """Detect short isolated prompt-echo hallucinations on non-speech audio."""
    if not hotwords:
        return False
    dur = float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))
    if dur > 2.5:
        return False
    text = str(seg.get("text") or "").strip().lower()
    hw_norm = {w.strip().lower() for w in hotwords if w.strip()}
    if not hw_norm or not text:
        return False
    tokens = [tok for tok in text.replace(",", " ").replace("，", " ").split() if tok]
    return bool(tokens and all(tok in hw_norm or "术语" in tok for tok in tokens) and float(seg.get("avg_logprob") or 0.0) < -0.55)


def write_auditable_outputs(
    out_dir: Path,
    raw_segments: list[dict[str, Any]],
    audio_duration: float,
    metadata: dict[str, Any],
    *,
    hotwords: list[str] | None = None,
) -> None:
    """Persist transcript, timestamped text, SRT, JSONL segments, and audit JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_segments: list[dict[str, Any]] = []
    filtered_count = 0
    hw_list = list(hotwords or [])
    for seg in raw_segments:
        if is_hallucinated_segment(seg) or _is_prompt_echo(seg, hw_list):
            filtered_count += 1
        else:
            clean_segments.append(seg)

    # Guard against lone low-confidence phantom phrase across a long instrumental video.
    total_spoken = sum(max(0.0, s["end"] - s["start"]) for s in clean_segments)
    if (
        audio_duration >= 30.0
        and len(clean_segments) <= 2
        and total_spoken < 2.5
        and all(float(s.get("no_speech_prob", 0.0)) > 0.35 or float(s.get("avg_logprob", 0.0)) < -0.75 for s in clean_segments)
    ):
        filtered_count += len(clean_segments)
        clean_segments = []

    plain_lines = [s["text"] for s in clean_segments]
    ts_lines = [f"[{format_line_ts(s['start'])} -> {format_line_ts(s['end'])}] {s['text']}" for s in clean_segments]

    srt_blocks: list[str] = []
    for idx, s in enumerate(clean_segments, start=1):
        srt_blocks.append(f"{idx}\n{format_srt_ts(s['start'])} --> {format_srt_ts(s['end'])}\n{s['text']}")

    (out_dir / "transcript.txt").write_text("\n".join(plain_lines) + ("\n" if plain_lines else ""), encoding="utf-8")
    (out_dir / "transcript_timestamped.txt").write_text(
        "\n".join(ts_lines) + ("\n" if ts_lines else ""),
        encoding="utf-8",
    )
    (out_dir / "subtitles.srt").write_text(
        "\n\n".join(srt_blocks) + ("\n" if srt_blocks else ""),
        encoding="utf-8",
    )

    with (out_dir / "segments.jsonl").open("w", encoding="utf-8") as f:
        for idx, seg in enumerate(clean_segments, start=1):
            payload = dict(seg)
            payload["segment_index"] = idx
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    covered_sec = round(sum(max(0.0, s["end"] - s["start"]) for s in clean_segments), 3)
    last_end = round(max((s["end"] for s in clean_segments), default=0.0), 3)
    char_count = sum(len(s["text"].replace(" ", "")) for s in clean_segments)
    speech_ratio = round(covered_sec / audio_duration, 4) if audio_duration > 0 else 0.0
    truncated = bool(audio_duration > 20.0 and len(clean_segments) > 0 and (audio_duration - last_end) > max(15.0, audio_duration * 0.45))

    info_payload = {
        **metadata,
        "audio_duration": audio_duration,
        "has_speech": len(clean_segments) > 0,
        "segment_count": len(clean_segments),
        "filtered_hallucinations": filtered_count,
        "covered_speech_seconds": covered_sec,
        "speech_ratio": speech_ratio,
        "last_segment_end": last_end,
        "char_count": char_count,
        "chars_per_minute": round((char_count / (audio_duration / 60.0)), 1) if audio_duration > 0 else 0.0,
        "truncated_suspected": truncated,
    }
    (out_dir / "asr_info.json").write_text(
        json.dumps(info_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for isolated faster-whisper transcription."""
    parser = argparse.ArgumentParser(description="Run isolated faster-whisper transcription.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--compute-type", default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--min-silence-ms", type=int, default=450)
    parser.add_argument("--speech-pad-ms", type=int, default=280)
    parser.add_argument("--initial-prompt", default=None)
    parser.add_argument("--hotwords", default=None)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)

    lang = None if args.language in (None, "", "auto") else args.language
    duration = read_wav_duration(args.audio)
    device, compute_type = resolve_device_and_compute(args.device, args.compute_type)
    fallback_note: str | None = None
    hotword_list = [h.strip() for h in str(args.hotwords or "").split(",") if h.strip()]
    native_hotwords_str = " ".join(hotword_list) if hotword_list else None

    try:
        model = _load_whisper_model(args.model, device, compute_type, args.offline)
        raw_segments, info = _transcribe_with_model(
            model,
            args.audio,
            lang,
            args.beam_size,
            args.min_silence_ms,
            args.speech_pad_ms,
            initial_prompt=args.initial_prompt,
            hotwords=native_hotwords_str,
        )
    except Exception as exc:
        if device == "cuda":
            fallback_note = f"CUDA fallback to CPU int8 due to: {exc}"
            print(f"[asr-worker] {fallback_note}", file=sys.stderr)
            device, compute_type = "cpu", "int8"
            model = _load_whisper_model(args.model, device, compute_type, args.offline)
            raw_segments, info = _transcribe_with_model(
                model,
                args.audio,
                lang,
                args.beam_size,
                args.min_silence_ms,
                args.speech_pad_ms,
                initial_prompt=args.initial_prompt,
                hotwords=native_hotwords_str,
            )
        else:
            raise

    meta = {
        "model": args.model,
        "device": device,
        "compute_type": compute_type,
        "requested_language": args.language or "auto",
        "detected_language": getattr(info, "language", lang) or "unknown",
        "language_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 3),
        "hotwords_used": hotword_list,
        "hotwords_mode": "native_hotwords" if native_hotwords_str else ("initial_prompt" if args.initial_prompt else "none"),
        "fallback_note": fallback_note,
    }
    write_auditable_outputs(args.output_dir, raw_segments, duration, meta, hotwords=hotword_list)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
