"""Unit tests for media ingest and portrait viewport auto-crop detection."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from video_rea_studio.config import Toolchain
from video_rea_studio.ingest import (
    CropRect,
    build_yt_dlp_command,
    detect_embedded_viewport_crop,
    is_url,
    probe_video,
)


def test_is_url_variants() -> None:
    assert is_url("https://v.douyin.com/abc123/")
    assert is_url("http://example.com/demo.mp4")
    assert not is_url(r"C:\Videos\demo.mp4")
    assert not is_url("./demo.mp4")


def test_crop_rect_ffmpeg_filter() -> None:
    rect = CropRect(x=0, y=476, width=720, height=406, reason="test")
    assert rect.to_ffmpeg_filter() == "crop=720:406:0:476"


def test_detect_embedded_viewport_ignores_douyin_center_pill() -> None:
    """Synthetic 720x1584 phone screen recording with centered '全屏观看' pill below viewport."""
    frame = np.zeros((1584, 720, 3), dtype=np.uint8)
    # Active 16:9 viewport between y=475 and y=881
    frame[475:881, :, :] = 180
    # Fake centered Douyin pill below viewport (x=260..460, y=915..955) -> margins remain black
    frame[915:955, 260:460, :] = 140

    rect = detect_embedded_viewport_crop([frame, frame.copy()])
    assert rect is not None
    assert rect.width == 720
    assert 400 <= rect.height <= 410
    assert 472 <= rect.y <= 478


def test_detect_embedded_viewport_skips_landscape() -> None:
    frame = np.full((720, 1280, 3), 160, dtype=np.uint8)
    assert detect_embedded_viewport_crop([frame]) is None


def test_build_yt_dlp_command_cookies_and_domestic_direct(tmp_path: Path) -> None:
    tc = Toolchain(
        ffmpeg="ffmpeg",
        ffprobe="ffprobe",
        rea_video_cmd=["rea-video"],
        rea_models_dir=tmp_path,
        faster_whisper_python=None,
        yt_dlp="yt-dlp",
        chinese_font=None,
        proxy_url="http://127.0.0.1:7897",
    )
    cookies_file = tmp_path / "cookies.txt"
    cookies_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    cmd = build_yt_dlp_command(
        "https://v.douyin.com/example123/",
        str(tmp_path / "source.%(ext)s"),
        tc,
        cookies_file=str(cookies_file),
    )
    assert "--proxy" in cmd and cmd[cmd.index("--proxy") + 1] == ""
    assert "--cookies" in cmd and str(cookies_file.resolve()) in cmd


def test_probe_video_locks_native_r_frame_rate_and_flags_vfr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_payload = {
        "format": {"duration": "12.0", "tags": {"title": "vfr_sample"}},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "25/1",
                "avg_frame_rate": "24810/1000",
            },
            {"codec_type": "audio", "codec_name": "aac"},
        ],
    }

    def _fake_run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["ffprobe"], returncode=0, stdout=json.dumps(fake_payload), stderr="")

    monkeypatch.setattr("video_rea_studio.ingest.subprocess.run", _fake_run)
    meta = probe_video(tmp_path / "sample.mp4", ffprobe="ffprobe")
    assert meta["fps"] == 25.0
    assert meta["r_frame_rate_fps"] == 25.0
    assert meta["avg_frame_rate_fps"] == 24.81
    assert abs(meta["fps_vfr_delta"] - 0.19) < 1e-3
    assert meta["vfr_or_rate_mismatch"] is True


def test_check_rea_video_available_and_missing_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from video_rea_studio.config import check_rea_video_available
    from video_rea_studio.rea_runner import run_rea_decompose

    ok_missing_exe, err_missing_exe = check_rea_video_available([str(tmp_path / "no_such_rea_video")])
    assert ok_missing_exe is False
    assert err_missing_exe is not None

    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    ok_mod, err_mod = check_rea_video_available([sys.executable, "-m", "rea_video"])
    assert ok_mod is False
    assert err_mod and "rea_video" in err_mod

    tc = Toolchain(
        ffmpeg="ffmpeg",
        ffprobe="ffprobe",
        rea_video_cmd=[sys.executable, "-m", "rea_video"],
        rea_models_dir=tmp_path,
        faster_whisper_python=None,
        yt_dlp=None,
        chinese_font=None,
        proxy_url=None,
    )
    with pytest.raises(RuntimeError, match="github.com/JuneYaooo/rea-video"):
        run_rea_decompose(tmp_path / "demo.mp4", tmp_path / "rea", tc, duration=10.0)
