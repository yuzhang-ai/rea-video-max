"""Unit tests for Playwright persistent browser Netscape cookie export."""

from __future__ import annotations

from pathlib import Path

from video_rea_studio.auth_browser import (
    format_netscape_cookies,
    pick_best_douyin_video_urls,
    write_cookies_file,
)


def test_format_netscape_cookies_valid_and_skips_incomplete() -> None:
    cookies = [
        {
            "domain": ".douyin.com",
            "path": "/",
            "secure": True,
            "expires": 1800000000.5,
            "name": "ttwid",
            "value": "sample_token_value",
        },
        {
            "domain": "www.douyin.com",
            "path": "/video",
            "secure": False,
            "expires": -1,
            "name": "session_flag",
            "value": "1",
        },
        {"domain": "", "name": "invalid", "value": "x"},
    ]
    out = format_netscape_cookies(cookies)
    lines = [ln for ln in out.splitlines() if ln and not ln.startswith("#")]
    assert len(lines) == 2
    assert lines[0] == ".douyin.com\tTRUE\t/\tTRUE\t1800000000\tttwid\tsample_token_value"
    assert lines[1] == "www.douyin.com\tFALSE\t/video\tFALSE\t0\tsession_flag\t1"


def test_write_cookies_file_atomic(tmp_path: Path) -> None:
    dst = tmp_path / "douyin_cookies.txt"
    count = write_cookies_file(
        [{"domain": ".douyin.com", "path": "/", "secure": True, "expires": 0, "name": "k", "value": "v"}],
        dst,
    )
    assert count == 1
    assert dst.is_file()
    assert "# Netscape HTTP Cookie File" in dst.read_text(encoding="utf-8")


def test_pick_best_douyin_video_urls_prefers_h264_1080p() -> None:
    aweme = {
        "video": {
            "bit_rate": [
                {"is_h265": 1, "bit_rate": 3_000_000, "play_addr": {"height": 1080, "url_list": ["https://v.douyinvod.com/h265.mp4"]}},
                {"is_h265": 0, "bit_rate": 1_800_000, "play_addr": {"height": 1080, "url_list": ["https://v.douyinvod.com/h264_1080.mp4"]}},
                {"is_h265": 0, "bit_rate": 900_000, "play_addr": {"height": 720, "url_list": ["https://v.douyinvod.com/h264_720.mp4"]}},
            ]
        }
    }
    ranked = pick_best_douyin_video_urls(aweme)
    assert ranked[0] == "https://v.douyinvod.com/h264_1080.mp4"
    assert ranked[1] == "https://v.douyinvod.com/h264_720.mp4"
    assert ranked[2] == "https://v.douyinvod.com/h265.mp4"
