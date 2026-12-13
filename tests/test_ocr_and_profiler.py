"""Unit tests for downsampled OCR planner/merger and runtime profiler."""

from __future__ import annotations

from video_rea_studio.ocr_runner import build_sampled_timestamps, merge_sampled_ocr_into_breakdown
from video_rea_studio.profiler import PipelineProfiler


def test_build_sampled_timestamps_covers_uniform_and_cuts() -> None:
    shots = [
        {"index": 1, "start": 0.0, "end": 3.0},
        {"index": 2, "start": 3.0, "end": 12.0},
    ]
    ts = build_sampled_timestamps(12.0, shots, sample_fps=0.5, min_gap_s=0.8)
    assert ts[0] == 0.0
    assert 3.35 in ts
    assert len(ts) >= 6


def test_merge_sampled_ocr_into_breakdown_populates_packaging_and_shots() -> None:
    bd = {
        "shots": [{"id": "shot_001", "index": 1, "start": 0.0, "end": 5.0}],
        "packaging": {},
    }
    sampled = {
        "timestamps_count": 4,
        "frames_ocr_ran": 3,
        "frames_reused": 1,
        "text_cues": [
            {"id": "sampled_001", "t0": 0.4, "t1": 2.4, "shot": 1, "kind": "label", "kind_zh": "文字标注", "text": "MANUALLY CHECKING", "conf": 0.95}
        ],
        "summary_zh": ["降采样 OCR 共分析 3 帧"],
    }
    merged = merge_sampled_ocr_into_breakdown(bd, sampled)
    assert len(merged["packaging"]["text_cues"]) == 1
    assert merged["shots"][0]["text"]["tracks"][0]["texts"] == ["MANUALLY CHECKING"]


def test_pipeline_profiler_records_stage() -> None:
    prof = PipelineProfiler()
    with prof.track("sample_stage", device="CPU") as st:
        st["note"] = "done"
    d = prof.to_dict()
    assert len(d["stages"]) == 1
    assert d["stages"][0]["stage"] == "sample_stage"
    assert d["stages"][0]["note"] == "done"
