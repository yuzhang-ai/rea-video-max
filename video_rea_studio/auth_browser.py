"""Persistent visible Playwright browser login helper for authenticated video downloads.

Launches an isolated persistent browser profile (reusing system Edge/Chrome when available,
no extra Chromium download required), lets the user complete login/verification in a real
visible window, and exports Netscape-format cookies to a private cache outside Git for yt-dlp.
Cookie values are never printed to stdout or logs.
"""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

PLATFORM_URLS: dict[str, str] = {
    "douyin": "https://www.douyin.com/",
    "bilibili": "https://www.bilibili.com/",
}


def default_auth_cache_dir() -> Path:
    """Return private user cache directory outside any Git workspace."""
    d = Path.home() / ".cache" / "video-rea-studio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_profile_dir(platform: str = "douyin") -> Path:
    """Return isolated persistent Playwright profile directory for a platform."""
    d = default_auth_cache_dir() / f"{platform}-profile"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_cookies_path(platform: str = "douyin") -> Path:
    """Return private Netscape cookies.txt path for yt-dlp."""
    return default_auth_cache_dir() / f"{platform}_cookies.txt"


def format_netscape_cookies(cookies: list[dict[str, Any]]) -> str:
    """Serialize Playwright cookie dicts into Netscape HTTP Cookie File format."""
    lines = [
        "# Netscape HTTP Cookie File",
        "# Generated locally by Video-REA-Studio for yt-dlp; keep outside Git.",
        "",
    ]
    for ck in cookies:
        domain = str(ck.get("domain") or "").strip()
        name = str(ck.get("name") or "").strip()
        value = str(ck.get("value") or "")
        if not domain or not name:
            continue
        include_sub = "TRUE" if domain.startswith(".") else "FALSE"
        path = str(ck.get("path") or "/")
        secure = "TRUE" if ck.get("secure") else "FALSE"
        raw_exp = ck.get("expires")
        try:
            exp_int = max(0, int(float(raw_exp))) if raw_exp not in (None, -1) else 0
        except (TypeError, ValueError):
            exp_int = 0
        lines.append(f"{domain}\t{include_sub}\t{path}\t{secure}\t{exp_int}\t{name}\t{value}")
    return "\n".join(lines) + "\n"


def write_cookies_file(cookies: list[dict[str, Any]], out_path: Path) -> int:
    """Write Netscape cookie file atomically and return cookie count (never logs values)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = format_netscape_cookies(cookies)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(out_path)
    return sum(1 for ck in cookies if ck.get("domain") and ck.get("name"))


def _launch_persistent_browser(pw: Any, profile_dir: Path, preferred_channel: str | None) -> Any:
    channels: list[str | None] = (
        [preferred_channel] if preferred_channel else ["msedge", "chrome", None]
    )
    last_exc: Exception | None = None
    for ch in channels:
        kwargs: dict[str, Any] = {
            "user_data_dir": str(profile_dir),
            "headless": False,
            "viewport": {"width": 1280, "height": 820},
            "locale": "zh-CN",
        }
        if ch is not None:
            kwargs["channel"] = ch
        try:
            return pw.chromium.launch_persistent_context(**kwargs), (ch or "chromium")
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue
    raise RuntimeError(f"Failed to launch Playwright persistent browser: {last_exc}")


def interactive_login_and_export(
    platform: str = "douyin",
    *,
    start_url: str | None = None,
    channel: str | None = None,
    timeout_seconds: int = 300,
    cookies_out: Path | None = None,
) -> dict[str, Any]:
    """Open visible persistent browser window, let user log in, and export cookies for yt-dlp."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "playwright is not installed. Run `pip install playwright` to enable persistent login."
        ) from exc

    profile_dir = default_profile_dir(platform)
    out_path = cookies_out or default_cookies_path(platform)
    url = start_url or PLATFORM_URLS.get(platform, "https://www.douyin.com/")

    saved_count = 0
    used_channel = channel or "auto"
    deadline = time.monotonic() + max(15, int(timeout_seconds))

    with sync_playwright() as pw:
        context, used_channel = _launch_persistent_browser(pw, profile_dir, channel)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=30000)

            # Periodically snapshot cookies while the user completes login/verification,
            # stopping cleanly once the user closes the browser window or timeout expires.
            while time.monotonic() < deadline:
                if not context.pages:
                    break
                try:
                    cur_cookies = context.cookies()
                    if cur_cookies:
                        saved_count = write_cookies_file(cur_cookies, out_path)
                except Exception:  # noqa: BLE001
                    break
                try:
                    context.pages[0].wait_for_timeout(2000)
                except Exception:  # noqa: BLE001
                    break
        finally:
            with contextlib.suppress(Exception):
                final_cookies = context.cookies()
                if final_cookies:
                    saved_count = write_cookies_file(final_cookies, out_path)
            with contextlib.suppress(Exception):
                context.close()

    return {
        "platform": platform,
        "browser_channel": used_channel,
        "profile_dir": str(profile_dir),
        "cookies_file": str(out_path),
        "cookie_count": saved_count,
    }


def _extract_aweme_id(url: str) -> str | None:
    m = re.search(r"video/(\d+)", url)
    return m.group(1) if m else None


def pick_best_douyin_video_urls(aweme: dict[str, Any]) -> list[str]:
    """Return ordered candidate playable MP4 URLs preferring H.264/AVC <=1080p for reliable FFmpeg decode."""
    video = aweme.get("video") or {}
    candidates: list[tuple[int, int, int, str]] = []

    for br in video.get("bit_rate") or []:
        play_addr = br.get("play_addr") or {}
        urls = [str(u) for u in (play_addr.get("url_list") or []) if isinstance(u, str) and u.startswith("http")]
        if not urls:
            continue
        is_h265 = int(br.get("is_h265") or 0)
        height = int(play_addr.get("height") or 0)
        bitrate = int(br.get("bit_rate") or 0)
        # Prefer <=1080p H.264 (is_h265==0), then higher bitrate within cap.
        h_penalty = 0 if (0 < height <= 1080) else 1
        pref_urls = sorted(urls, key=lambda u: (0 if "douyinvod.com" in u else 1))
        for u in pref_urls:
            candidates.append((h_penalty, is_h265, -bitrate, u))

    # Sort cleanly by (height<=1080?, H.264 first, highest bitrate)
    ranked: list[str] = []
    seen: set[str] = set()
    for item in sorted(candidates, key=lambda x: (x[0], x[1], x[2])):
        u = item[3]
        if u not in seen:
            seen.add(u)
            ranked.append(u)

    for u in (video.get("play_addr") or {}).get("url_list") or []:
        if isinstance(u, str) and u.startswith("http") and u not in seen:
            seen.add(u)
            ranked.append(u)
    return ranked


def download_douyin_via_persistent_browser(
    url: str,
    dest_mp4: Path,
    *,
    ffmpeg: str = "ffmpeg",
    channel: str | None = None,
    timeout_seconds: int = 45,
) -> Path:
    """Fetch authenticated Douyin detail via the user's saved persistent browser profile and save MP4.

    Falls back cleanly from yt-dlp when Douyin's web detail API requires live JS request signing.
    Never prints cookies or signed CDN URLs.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "playwright is required for persistent-browser Douyin downloads (`pip install playwright`)."
        ) from exc

    profile_dir = default_profile_dir("douyin")
    cookies_out = default_cookies_path("douyin")
    dest_mp4.parent.mkdir(parents=True, exist_ok=True)

    detail_holder: dict[str, Any] = {}
    ua_holder: list[str] = []

    with sync_playwright() as pw:
        context, _ = _launch_persistent_browser(pw, profile_dir, channel)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            ua_holder.append(str(page.evaluate("() => navigator.userAgent")))

            def _on_response(resp: Any) -> None:
                if detail_holder:
                    return
                r_url = str(resp.url)
                if "aweme/v1/web/aweme/detail" not in r_url:
                    return
                with contextlib.suppress(Exception):
                    body = resp.json()
                    if isinstance(body, dict) and isinstance(body.get("aweme_detail"), dict):
                        detail_holder["aweme_detail"] = body["aweme_detail"]

            page.on("response", _on_response)
            nav_url = url
            aid_match = _extract_aweme_id(url)
            if aid_match and "iesdouyin.com" in url.lower():
                nav_url = f"https://www.douyin.com/video/{aid_match}"
            page.goto(nav_url, wait_until="domcontentloaded", timeout=30000)

            deadline = time.monotonic() + max(15, int(timeout_seconds))
            while time.monotonic() < deadline and not detail_holder:
                if not context.pages:
                    break
                with contextlib.suppress(Exception):
                    page.wait_for_timeout(500)

            with contextlib.suppress(Exception):
                cur_cookies = context.cookies()
                if cur_cookies:
                    write_cookies_file(cur_cookies, cookies_out)
        finally:
            with contextlib.suppress(Exception):
                context.close()

    aweme = detail_holder.get("aweme_detail")
    if not aweme:
        raise RuntimeError(
            "Could not capture Douyin video detail in persistent browser session. "
            "Run `rea-studio login douyin` to complete any pending login or verification, then retry."
        )

    # Persist non-secret platform metadata (title, desc, cover_url, stats, music label) for Packaging Triad forensics.
    with contextlib.suppress(Exception):
        stats = aweme.get("statistics") or {}
        video_obj = aweme.get("video") or {}
        cover_urls: list[str] = []
        for ck in ("cover", "origin_cover", "dynamic_cover"):
            node = video_obj.get(ck)
            if isinstance(node, dict):
                cover_urls.extend(
                    str(u) for u in (node.get("url_list") or []) if isinstance(u, str) and u.startswith("http")
                )
        music_obj = aweme.get("music") or {}
        author_obj = aweme.get("author") or {}
        desc_txt = str(aweme.get("desc") or "").strip()
        item_title = str(aweme.get("item_title") or aweme.get("preview_title") or "").strip()
        create_ts = aweme.get("create_time")
        pub_iso = ""
        if isinstance(create_ts, (int, float)) and create_ts > 0:
            pub_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(create_ts)))
        meta_payload = {
            "platform": "douyin",
            "video_id": str(aweme.get("aweme_id") or _extract_aweme_id(url) or ""),
            "author_nickname": str(author_obj.get("nickname") or "").strip(),
            "title": item_title or desc_txt,
            "desc": desc_txt,
            "cover_url": cover_urls[0] if cover_urls else "",
            "publish_time": pub_iso,
            "likes": stats.get("digg_count"),
            "comments": stats.get("comment_count"),
            "collects": stats.get("collect_count"),
            "shares": stats.get("share_count"),
            "music_title": str(music_obj.get("title") or "").strip(),
            "music_author": str(music_obj.get("author") or "").strip(),
        }
        (dest_mp4.parent / "platform_meta.json").write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    cand_urls = pick_best_douyin_video_urls(aweme)
    if not cand_urls:
        raise RuntimeError("Douyin detail response contained no playable video URLs.")

    ua = ua_holder[0] if ua_holder else "Mozilla/5.0"
    last_err = "unknown download error"
    for cand in cand_urls[:6]:
        tmp_path = dest_mp4.with_suffix(".dl.mp4")
        tmp_path.unlink(missing_ok=True)
        try:
            req = urllib.request.Request(
                cand,
                headers={"User-Agent": ua, "Referer": "https://www.douyin.com/"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out_f.write(chunk)
            if tmp_path.is_file() and tmp_path.stat().st_size > 10_000:
                # Verify stream is cleanly readable by FFmpeg before accepting.
                chk = subprocess.run(
                    [ffmpeg, "-v", "error", "-i", str(tmp_path), "-t", "1", "-f", "null", "-"],
                    check=False,
                    capture_output=True,
                )
                if chk.returncode == 0:
                    tmp_path.replace(dest_mp4)
                    return dest_mp4
                last_err = "FFmpeg stream check failed on candidate stream"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        finally:
            tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"All Douyin candidate video streams failed ({last_err}).")
