"""Media ingestion: URL resolution, phone screen-recording auto-crop, and FFprobe/FFmpeg integrity checks."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .auth_browser import default_cookies_path, download_douyin_via_persistent_browser
from .config import Toolchain

_DOUYIN_RE = re.compile(r"(?:douyin\.com|iesdouyin\.com)", re.IGNORECASE)
_DOMESTIC_DIRECT_RE = re.compile(r"(?:douyin\.com|iesdouyin\.com|bilibili\.com|b23\.tv)", re.IGNORECASE)


@dataclass(frozen=True)
class CropRect:
    """Even-aligned FFmpeg crop rectangle."""

    x: int
    y: int
    width: int
    height: int
    reason: str

    def to_ffmpeg_filter(self) -> str:
        return f"crop={self.width}:{self.height}:{self.x}:{self.y}"


@dataclass(frozen=True)
class IngestResult:
    """Prepared media metadata passed downstream."""

    original_source: str
    raw_video_path: Path
    working_video_path: Path
    duration: float
    raw_width: int
    raw_height: int
    work_width: int
    work_height: int
    fps: float
    has_audio: bool
    cropped: bool
    crop_rect: CropRect | None
    is_screen_recording_ui: bool
    warnings: list[str]
    r_frame_rate_fps: float = 0.0
    avg_frame_rate_fps: float = 0.0
    fps_vfr_delta: float = 0.0
    vfr_or_rate_mismatch: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["raw_video_path"] = str(self.raw_video_path)
        data["working_video_path"] = str(self.working_video_path)
        return data


def is_url(source: str) -> bool:
    parsed = urllib.parse.urlparse(source.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _parse_fps(rate: str | None) -> float:
    if not rate:
        return 0.0
    text = str(rate).strip()
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return round(num / den, 3) if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        val = float(text)
        return round(val, 3) if val > 0 else 0.0
    except ValueError:
        return 0.0


def probe_video(video_path: Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    """Read exact container & stream metadata via ffprobe (locking native r_frame_rate & VFR delta)."""
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    info = json.loads(res.stdout or "{}")
    streams = info.get("streams") or []
    fmt = info.get("format") or {}
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {video_path}")

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    # Handle mobile portrait videos stored with 90/270 rotation metadata.
    rotation = 0
    for sd in v_stream.get("side_data_list") or []:
        if "rotation" in sd:
            rotation = round(float(sd["rotation"]))
            break
    if not rotation and isinstance(v_stream.get("tags"), dict) and "rotate" in v_stream["tags"]:
        rotation = round(float(v_stream["tags"]["rotate"]))
    if abs(rotation) % 180 == 90:
        width, height = height, width

    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    r_fps = _parse_fps(v_stream.get("r_frame_rate"))
    avg_fps = _parse_fps(v_stream.get("avg_frame_rate"))
    # Prefer sensible native r_frame_rate (<= 240fps) as canonical fps; fallback to avg_frame_rate.
    fps = r_fps if 0.0 < r_fps <= 240.0 else (avg_fps if avg_fps > 0.0 else r_fps)
    fps_vfr_delta = round(abs(r_fps - avg_fps), 3) if (r_fps > 0.0 and avg_fps > 0.0) else 0.0
    vfr_or_rate_mismatch = fps_vfr_delta > 0.05
    return {
        "duration": round(duration, 3),
        "width": width,
        "height": height,
        "fps": fps,
        "r_frame_rate_fps": r_fps,
        "avg_frame_rate_fps": avg_fps,
        "fps_vfr_delta": fps_vfr_delta,
        "vfr_or_rate_mismatch": vfr_or_rate_mismatch,
        "has_audio": a_stream is not None,
        "v_codec": v_stream.get("codec_name"),
        "a_codec": a_stream.get("codec_name") if a_stream else None,
        "tags": fmt.get("tags") or {},
    }


def analyze_duplicate_frame_cadence(
    frames_gray: list[np.ndarray] | np.ndarray,
    *,
    dup_mad_threshold: float = 0.05,
    min_dup_ratio: float = 0.10,
) -> dict[str, Any]:
    """Inspect consecutive grayscale frames for periodic near-zero diffs (pulldown / FPS re-encode)."""
    n_frames = len(frames_gray)
    if n_frames < 4:
        return {
            "frames_analyzed": n_frames,
            "pairs_analyzed": max(0, n_frames - 1),
            "duplicate_pairs": 0,
            "active_pairs": max(0, n_frames - 1),
            "duplicate_ratio": 0.0,
            "high_duplicate_ratio": False,
            "median_cadence_period": None,
            "cadence_regularity": 0.0,
            "steady_cadence": False,
            "pulldown_suspected": False,
            "pulldown_warning": None,
            "duplicate_pair_indices": [],
        }

    mads: list[float] = []
    prev = np.asarray(frames_gray[0], dtype=np.float32)
    for i in range(1, n_frames):
        curr = np.asarray(frames_gray[i], dtype=np.float32)
        mads.append(float(np.mean(np.abs(curr - prev))))
        prev = curr

    pairs = len(mads)
    dup_indices = [i for i, m in enumerate(mads) if m < dup_mad_threshold]
    dup_count = len(dup_indices)
    active_count = pairs - dup_count
    dup_ratio = dup_count / float(pairs)
    high_dup = dup_ratio > min_dup_ratio

    gaps = [dup_indices[k + 1] - dup_indices[k] for k in range(len(dup_indices) - 1)]
    med_period: float | None = round(float(np.median(gaps)), 2) if gaps else None
    if len(gaps) >= 2 and med_period is not None:
        regularity = float(sum(1 for g in gaps if abs(g - med_period) <= 1.0) / len(gaps))
    else:
        regularity = 0.0

    # Periodic pulldown/re-encode requires: >min_dup_ratio duplicates, real motion between duplicates,
    # an inter-duplicate period in [2, 12] frames (excludes static holds where gap==1), and steady cadence.
    steady_cadence = bool(
        high_dup
        and active_count >= max(3, int(pairs * 0.20))
        and med_period is not None
        and 2.0 <= med_period <= 12.0
        and regularity >= 0.70
    )
    warning: str | None = None
    if steady_cadence:
        warning = (
            f"Periodic duplicate frames detected ({dup_ratio * 100:.1f}% pairs with MAD<{dup_mad_threshold}, "
            f"median period {med_period:.1f}f, regularity {regularity * 100:.0f}%) — "
            "possible frame-rate conversion/pulldown (e.g. 25->30fps or 15->30fps)."
        )

    return {
        "frames_analyzed": n_frames,
        "pairs_analyzed": pairs,
        "duplicate_pairs": dup_count,
        "active_pairs": active_count,
        "duplicate_ratio": round(dup_ratio, 4),
        "high_duplicate_ratio": high_dup,
        "median_cadence_period": med_period,
        "cadence_regularity": round(regularity, 3),
        "steady_cadence": steady_cadence,
        "pulldown_suspected": steady_cadence,
        "pulldown_warning": warning,
        "duplicate_pair_indices": dup_indices[:40],
    }


def detect_duplicate_frame_cadence(
    video_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    max_frames: int = 100,
    *,
    dup_mad_threshold: float = 0.05,
    min_dup_ratio: float = 0.10,
) -> dict[str, Any]:
    """Decode up to `max_frames` tiny 160x90 grayscale frames via rawvideo pipe and detect pulldown cadence."""
    w, h = 160, 90
    frame_bytes = w * h
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-frames:v",
        str(max(4, int(max_frames))),
        "-fps_mode",
        "passthrough",
        "-vf",
        f"scale={w}:{h}:flags=area,format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frames: list[np.ndarray] = []
    try:
        assert proc.stdout is not None
        while len(frames) < max_frames:
            chunk = proc.stdout.read(frame_bytes)
            if len(chunk) < frame_bytes:
                break
            frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape(h, w).copy())
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait()

    return analyze_duplicate_frame_cadence(
        frames,
        dup_mad_threshold=dup_mad_threshold,
        min_dup_ratio=min_dup_ratio,
    )


def verify_full_decode(media_path: Path, ffmpeg: str = "ffmpeg", audio_only: bool = False) -> None:
    """Decode the entire stream to ensure downloaded files are not truncated/obfuscated."""
    cmd = [ffmpeg, "-v", "error", "-xerror", "-i", str(media_path)]
    if audio_only:
        cmd.append("-vn")
    cmd.extend(["-f", "null", os.devnull])
    res = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        tail = (res.stderr or "").strip().splitlines()[-3:]
        raise RuntimeError("FFmpeg full-stream decode failed: " + (" | ".join(tail) or "unknown error"))


def detect_embedded_viewport_crop(
    frames: list[np.ndarray],
    *,
    dark_thresh: float = 12.0,
) -> CropRect | None:
    """Detect a landscape/square video embedded inside a portrait phone screen recording.

    Uses outer-edge luminance strips so centered overlay pills (like Douyin's '全屏观看'
    button) below the viewport do not stretch the bottom boundary.
    """
    if not frames:
        return None
    med = np.median(np.stack([f.astype(np.float32) for f in frames], axis=0), axis=0)
    height, width = med.shape[:2]

    # Only inspect portrait containers likely to hold an embedded landscape/square player.
    if height <= width * 1.25:
        return None

    margin_start = max(4, int(width * 0.02))
    margin_end = max(margin_start + 8, int(width * 0.25))
    right_start = min(width - 8, int(width * 0.72))
    right_end = min(width - 4, int(width * 0.96))

    left_luma = med[:, margin_start:margin_end, :].mean(axis=(1, 2))
    right_luma = med[:, right_start:right_end, :].mean(axis=(1, 2))
    full_luma = med.mean(axis=(1, 2))
    # A row is part of the black letterbox gap if left/full margins are near black.
    is_dark = (left_luma < dark_thresh) & (
        (right_luma < dark_thresh * 2.2) | (full_luma < dark_thresh * 1.5)
    )

    runs: list[tuple[int, int, int]] = []
    in_active = False
    start = 0
    for y in range(height):
        bright = not bool(is_dark[y])
        if bright and not in_active:
            in_active = True
            start = y
        elif (not bright or y == height - 1) and in_active:
            end = y if not bright else height
            in_active = False
            runs.append((end - start, start, end))

    # Pick the largest interior band surrounded by significant dark padding above & below.
    best: tuple[int, int, int] | None = None
    for span, y0, y1 in runs:
        if span < height * 0.18 or span > height * 0.72:
            continue
        dark_above = int(is_dark[max(0, y0 - 80) : y0].sum())
        dark_below = int(is_dark[y1 : min(height, y1 + 80)].sum())
        if dark_above >= 20 and dark_below >= 20 and (best is None or span > best[0]):
            best = (span, y0, y1)

    if best is None:
        return None

    _, y0, y1 = best
    # Align to even pixel boundaries for H.264/yuv420p encoding.
    y0_even = y0 - (y0 % 2)
    h_even = (y1 - y0_even) - ((y1 - y0_even) % 2)
    w_even = width - (width % 2)
    if h_even < 120 or w_even < 120:
        return None
    return CropRect(
        x=0,
        y=y0_even,
        width=w_even,
        height=h_even,
        reason=f"Auto-cropped embedded {w_even}x{h_even} viewport from {width}x{height} phone screen recording",
    )


def sample_frames_for_crop(video_path: Path, duration: float, ffmpeg: str = "ffmpeg") -> list[np.ndarray]:
    """Sample up to 6 frames across the video using Pillow (safe on non-ASCII Windows paths)."""
    if duration <= 0:
        return []
    times = np.linspace(max(0.2, duration * 0.05), max(0.3, duration * 0.92), num=6)
    frames: list[np.ndarray] = []
    with tempfile.TemporaryDirectory(prefix="vrs_crop_") as tmp:
        for idx, t in enumerate(times):
            out_img = Path(tmp) / f"f_{idx}.jpg"
            cmd = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-ss",
                f"{t:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                str(out_img),
            ]
            subprocess.run(cmd, check=False, capture_output=True)
            if out_img.is_file():
                with Image.open(out_img) as im:
                    frames.append(np.array(im.convert("RGB")))
    return frames


def build_yt_dlp_command(
    url: str,
    out_tpl: str,
    toolchain: Toolchain,
    *,
    browser_cookies: str | None = None,
    cookies_file: str | None = None,
) -> list[str]:
    """Construct yt-dlp download command handling domestic direct routing and cookies."""
    if not toolchain.yt_dlp:
        raise RuntimeError(
            "yt-dlp was not found on PATH. Provide a local video path or install yt-dlp."
        )
    cmd = [
        toolchain.yt_dlp,
        "--no-update",
        "--no-playlist",
        "-f",
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        out_tpl,
    ]
    if _DOMESTIC_DIRECT_RE.search(url):
        cmd.extend(["--proxy", ""])
    elif toolchain.proxy_url:
        cmd.extend(["--proxy", toolchain.proxy_url])

    if cookies_file:
        cmd.extend(["--cookies", str(Path(cookies_file).expanduser().resolve())])
    elif browser_cookies:
        cmd.extend(["--cookies-from-browser", browser_cookies])
    cmd.append(url)
    return cmd


def download_from_url(
    url: str,
    dest_dir: Path,
    toolchain: Toolchain,
    *,
    browser_cookies: str | None = None,
    cookies_file: str | None = None,
) -> Path:
    """Download a reference video URL to `dest_dir/source.mp4` via yt-dlp."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_tpl = str(dest_dir / "source.%(ext)s")
    effective_cookies = cookies_file
    if not effective_cookies and not browser_cookies and _DOUYIN_RE.search(url):
        cached = default_cookies_path("douyin")
        if cached.is_file() and cached.stat().st_size > 80:
            effective_cookies = str(cached)

    cmd = build_yt_dlp_command(
        url,
        out_tpl,
        toolchain,
        browser_cookies=browser_cookies,
        cookies_file=effective_cookies,
    )

    env = dict(os.environ)
    if _DOMESTIC_DIRECT_RE.search(url):
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(k, None)

    res = subprocess.run(
        cmd,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    mp4_path = dest_dir / "source.mp4"
    if res.returncode != 0 or not mp4_path.is_file():
        err_tail = (res.stderr or res.stdout or "").strip().splitlines()[-5:]
        err_msg = " | ".join(err_tail)
        # Fallback to persistent authenticated Playwright browser when yt-dlp hits Douyin web-detail 403.
        if _DOUYIN_RE.search(url) and not browser_cookies:
            try:
                return download_douyin_via_persistent_browser(url, mp4_path, ffmpeg=toolchain.ffmpeg)
            except Exception as pw_exc:
                raise RuntimeError(
                    f"yt-dlp failed on Douyin ({err_msg}); persistent browser fallback also failed: {pw_exc}"
                ) from pw_exc
        if "Could not copy Chrome cookie database" in err_msg:
            raise RuntimeError(
                "Windows Chrome/Edge is currently open and locks its SQLite cookie database. "
                "Run `rea-studio login douyin` once to save an isolated persistent browser session, "
                "or pass `--cookies <cookies.txt>`.\n"
                f"Detail: {err_msg}"
            )
        raise RuntimeError(f"Video download failed: {err_msg}")
    return mp4_path


def prepare_media(
    source: str,
    work_dir: Path,
    toolchain: Toolchain,
    *,
    crop_mode: str = "auto",
    browser_cookies: str | None = None,
    cookies_file: str | None = None,
) -> IngestResult:
    """Resolve URL or local path, validate stream decoding, and auto-crop phone recordings."""
    work_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    if is_url(source):
        raw_path = download_from_url(
            source,
            work_dir / "download",
            toolchain,
            browser_cookies=browser_cookies,
            cookies_file=cookies_file,
        )
    else:
        raw_path = Path(source).expanduser().resolve()
        if not raw_path.is_file():
            raise FileNotFoundError(f"Input video not found: {raw_path}")

    meta = probe_video(raw_path, toolchain.ffprobe)
    verify_full_decode(raw_path, toolchain.ffmpeg)
    if meta.get("vfr_or_rate_mismatch"):
        warnings.append(
            f"VFR or frame-rate mismatch detected: r_frame_rate={meta['r_frame_rate_fps']}fps vs "
            f"avg_frame_rate={meta['avg_frame_rate_fps']}fps (delta={meta['fps_vfr_delta']}fps)."
        )

    crop_rect: CropRect | None = None
    is_screen_ui = False
    working_path = raw_path
    work_w, work_h = meta["width"], meta["height"]

    if crop_mode == "auto":
        frames = sample_frames_for_crop(raw_path, meta["duration"], toolchain.ffmpeg)
        crop_rect = detect_embedded_viewport_crop(frames)
        if crop_rect is not None:
            is_screen_ui = True
            cropped_path = work_dir / "clean_input.mp4"
            cmd = [
                toolchain.ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(raw_path),
                "-vf",
                crop_rect.to_ffmpeg_filter(),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy" if meta["has_audio"] else "aac",
                str(cropped_path),
            ]
            subprocess.run(cmd, check=True)
            working_path = cropped_path
            work_w, work_h = crop_rect.width, crop_rect.height
            warnings.append(
                f"{crop_rect.reason}; persistent mobile UI icons (if any inside viewport) remain visible."
            )
    elif crop_mode == "off":
        pass
    else:
        raise ValueError(f"Unsupported crop_mode: {crop_mode!r}")

    # Copy working video reference if external path stays unaltered? Keep direct reference to avoid disk bloat.
    if working_path == raw_path and raw_path.parent == work_dir / "download":
        shutil.copy2(raw_path, work_dir / "clean_input.mp4")
        working_path = work_dir / "clean_input.mp4"

    return IngestResult(
        original_source=source,
        raw_video_path=raw_path,
        working_video_path=working_path,
        duration=meta["duration"],
        raw_width=meta["width"],
        raw_height=meta["height"],
        work_width=work_w,
        work_height=work_h,
        fps=meta["fps"],
        has_audio=meta["has_audio"],
        cropped=crop_rect is not None,
        crop_rect=crop_rect,
        is_screen_recording_ui=is_screen_ui,
        warnings=warnings,
        r_frame_rate_fps=float(meta.get("r_frame_rate_fps") or 0.0),
        avg_frame_rate_fps=float(meta.get("avg_frame_rate_fps") or 0.0),
        fps_vfr_delta=float(meta.get("fps_vfr_delta") or 0.0),
        vfr_or_rate_mismatch=bool(meta.get("vfr_or_rate_mismatch")),
    )
