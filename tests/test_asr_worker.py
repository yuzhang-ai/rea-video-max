"""Unit tests for the isolated faster-whisper worker hallucination & output guards."""

from __future__ import annotations

import json
from pathlib import Path

from video_rea_studio._fw_worker import (
    _is_prompt_echo,
    format_srt_ts,
    is_hallucinated_segment,
    write_auditable_outputs,
)
from video_rea_studio.asr_runner import build_initial_prompt


def test_format_srt_ts() -> None:
    assert format_srt_ts(0.0) == "00:00:00,000"
    assert format_srt_ts(65.432) == "00:01:05,432"


def test_hallucination_guard_filters_noise_and_phantom_music() -> None:
    phantom = {"start": 10.0, "end": 11.2, "text": "Thank you.", "avg_logprob": -1.2, "no_speech_prob": 0.85, "compression_ratio": 1.1}
    assert is_hallucinated_segment(phantom) is True

    valid = {"start": 0.3, "end": 2.1, "text": "大家好今天聊一下Harness", "avg_logprob": -0.25, "no_speech_prob": 0.04, "compression_ratio": 1.05}
    assert is_hallucinated_segment(valid) is False


def test_write_auditable_outputs_drops_lone_instrumental_phantom(tmp_path: Path) -> None:
    raw = [
        {
            "id": 1,
            "start": 42.0,
            "end": 43.0,
            "text": "字幕由社区提供",
            "avg_logprob": -0.9,
            "no_speech_prob": 0.55,
            "compression_ratio": 1.1,
            "words": [],
        }
    ]
    write_auditable_outputs(tmp_path, raw, audio_duration=120.0, metadata={"model": "large-v3-turbo"})
    info = json.loads((tmp_path / "asr_info.json").read_text(encoding="utf-8"))
    assert info["has_speech"] is False
    assert info["filtered_hallucinations"] == 1
    assert (tmp_path / "transcript.txt").read_text(encoding="utf-8") == ""


def test_hotword_prompt_and_echo_guard() -> None:
    prompt = build_initial_prompt(["Claude", "沙箱"])
    assert prompt == "词汇参考：Claude、沙箱"
    assert build_initial_prompt([]) is None

    echo = {"start": 10.0, "end": 11.2, "text": "Claude", "avg_logprob": -0.75}
    assert _is_prompt_echo(echo, ["Claude", "沙箱"]) is True
    real = {"start": 10.0, "end": 11.2, "text": "我们用Claude来写代码", "avg_logprob": -0.2}
    assert _is_prompt_echo(real, ["Claude"]) is False
