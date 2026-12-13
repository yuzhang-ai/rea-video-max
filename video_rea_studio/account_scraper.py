"""Account-level video catalog ingestion & deterministic metric enrichment (拆账号 Stage 1).

Supports 4 account sources cleanly:
1. `local_dir`: scans local Video-REA-Studio run folders (v1 & v2) and/or raw video files offline.
2. `manifest_json`: normalizes local catalog JSON files (including `douyin-open-cli` shapes).
3. `douyin`: reads authenticated user profile + paginated posts via persistent Playwright browser.
4. `bilibili`: fetches flat playlist metadata via `yt-dlp` with direct domestic routing and cookies.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from video_rea_studio.auth_browser import (
    default_cookies_path,
    default_profile_dir,
    write_cookies_file,
)
from video_rea_studio.config import resolve_yt_dlp
from video_rea_studio.v2_schema import SCHEMA_VERSION, utc_now_iso

_VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v"})
_HASHTAG_RE = re.compile(r"#([^\s#\[\]【】()（）,，。!！?？;；:：/\\|]+)")
_NUM_UNIT_RE = re.compile(r"^\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*([万亿wWkKmM]?)\s*$")
_HMS_RE = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*$")

_DOUYIN_HOSTS = ("douyin.com", "iesdouyin.com")
_BILIBILI_HOSTS = ("bilibili.com", "b23.tv")

_TRACKED_MISSING_KEYS: tuple[str, ...] = (
    "views",
    "likes",
    "comments",
    "collects",
    "shares",
    "duration_s",
    "publish_time",
)


def _host_matches(host: str, suffixes: tuple[str, ...]) -> bool:
    h = host.lower().strip().rstrip(".")
    return any(h == s or h.endswith(f".{s}") for s in suffixes)


def detect_account_platform(source: str) -> str:
    """Detect account source platform: `local_dir`, `manifest_json`, `douyin`, or `bilibili`."""
    raw = str(source or "").strip()
    if not raw:
        raise ValueError("Account source cannot be empty.")

    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        host = parsed.hostname or ""
        if _host_matches(host, _DOUYIN_HOSTS):
            return "douyin"
        if _host_matches(host, _BILIBILI_HOSTS):
            return "bilibili"
        raise ValueError(
            f"Unsupported account platform URL: {raw!r}. "
            "Supported URLs: Douyin (douyin.com / v.douyin.com) and Bilibili (space.bilibili.com / b23.tv)."
        )

    if parsed.scheme and len(parsed.scheme) > 1:
        # Non-HTTP URI scheme (e.g. ftp://, file://, invalid://) — reject cleanly.
        raise ValueError(f"Unsupported account source scheme: {raw!r}")

    path = Path(raw).expanduser()
    if path.is_dir():
        return "local_dir"
    if path.is_file():
        if path.suffix.lower() == ".json":
            return "manifest_json"
        raise ValueError(
            f"Unsupported local file type for account catalog: {path.name!r}. Expected a .json manifest or directory."
        )

    # Support scheme-less Douyin/Bilibili host strings such as `space.bilibili.com/12345`.
    first_seg = raw.split("/", 1)[0].split("?", 1)[0].lower()
    if "." in first_seg:
        if _host_matches(first_seg, _DOUYIN_HOSTS):
            return "douyin"
        if _host_matches(first_seg, _BILIBILI_HOSTS):
            return "bilibili"

    raise ValueError(
        f"Unsupported or non-existent account source: {raw!r}. "
        "Provide an existing local directory, .json manifest, Douyin user URL, or Bilibili space URL."
    )


def _parse_int_metric(val: Any) -> int | None:
    """Parse count metrics defensively (int/float/Chinese 万/亿/k/m strings -> non-negative int)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float):
        if not math.isfinite(val) or val < 0:
            return None
        return round(val)
    text = str(val).strip()
    if not text or text in ("-", "--", "null", "None", "N/A", "未知"):
        return None
    m = _NUM_UNIT_RE.match(text)
    if not m:
        return None
    num = float(m.group(1).replace(",", ""))
    unit = m.group(2).lower()
    mult = 1.0
    if unit in ("万", "w"):
        mult = 10_000.0
    elif unit == "亿":
        mult = 100_000_000.0
    elif unit == "k":
        mult = 1_000.0
    elif unit == "m":
        mult = 1_000_000.0
    out = num * mult
    if not math.isfinite(out) or out < 0:
        return None
    return round(out)


def _parse_duration_s(val: Any, *, assume_ms_if_large: bool = False) -> float | None:
    """Parse duration into positive float seconds (supports float/int, ms, and MM:SS / HH:MM:SS)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0:
            return None
        if assume_ms_if_large and fval > 1000.0:
            fval /= 1000.0
        return round(fval, 2)
    text = str(val).strip()
    if not text or text in ("-", "null", "None"):
        return None
    m_hms = _HMS_RE.match(text)
    if m_hms:
        h = int(m_hms.group(1) or 0)
        mins = int(m_hms.group(2))
        secs = float(m_hms.group(3))
        total = h * 3600.0 + mins * 60.0 + secs
        return round(total, 2) if total > 0 else None
    try:
        fval = float(text.rstrip("sS秒"))
        if not math.isfinite(fval) or fval <= 0:
            return None
        if assume_ms_if_large and fval > 1000.0:
            fval /= 1000.0
        return round(fval, 2)
    except ValueError:
        return None


def _parse_publish_time(val: Any) -> str | None:
    """Normalize epoch seconds/ms, YYYYMMDD, or ISO strings into canonical UTC ISO-8601."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        ts = float(val)
        if not math.isfinite(ts) or ts <= 0:
            return None
        if ts > 10_000_000_000:
            ts /= 1000.0
        try:
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OSError, OverflowError, ValueError):
            return None

    text = str(val).strip()
    if not text or text in ("-", "null", "None"):
        return None

    if text.isdigit():
        if len(text) == 8:
            try:
                dt = datetime.strptime(text, "%Y%m%d").replace(tzinfo=timezone.utc)
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                return None
        return _parse_publish_time(int(text))

    iso_cand = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_cand)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
    return None


def _duration_bucket(duration_s: float | None) -> str:
    if duration_s is None or duration_s <= 0:
        return "unknown"
    if duration_s < 30.0:
        return "<30s"
    if duration_s < 60.0:
        return "30s-1m"
    if duration_s < 180.0:
        return "1m-3m"
    if duration_s < 420.0:
        return "3m-7m"
    return ">7m"


def _extract_hashtags(title: str, desc: str, existing: Any = None) -> list[str]:
    tags: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        cleaned = tok.strip().lstrip("#").strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            tags.append(f"#{cleaned}")

    if isinstance(existing, list):
        for item in existing:
            if isinstance(item, str):
                _add(item)
            elif isinstance(item, dict) and item.get("hashtag_name"):
                _add(str(item["hashtag_name"]))

    for text in (title, desc):
        for match in _HASHTAG_RE.findall(text or ""):
            _add(match)
    return tags


def _performance_tier(outlier_score: float | None) -> str:
    if outlier_score is None:
        return "unscored"
    if outlier_score >= 2.0:
        return "viral_outlier"
    if outlier_score >= 1.2:
        return "above_median"
    if outlier_score >= 0.6:
        return "baseline"
    return "underperform"


def compute_catalog_metrics(
    items: list[dict[str, Any]],
    *,
    as_of_iso: str | None = None,
) -> list[dict[str, Any]]:
    """Deterministically enrich catalog video items with outlier score, ratios, tiers, and missingness."""
    if not items:
        return []

    ref_iso = _parse_publish_time(as_of_iso) if as_of_iso else utc_now_iso()
    ref_dt: datetime | None = None
    if ref_iso:
        with contextlib.suppress(ValueError):
            ref_dt = datetime.fromisoformat(ref_iso.replace("Z", "+00:00"))

    parsed_rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(items):
        item = dict(raw)
        video_id = str(item.get("video_id") or item.get("id") or f"vid_{idx + 1:03d}").strip()
        title = str(item.get("title") or "").strip()
        desc = str(item.get("desc") or item.get("description") or "").strip()
        if not title and desc:
            title = desc.splitlines()[0].strip()[:120]

        views = _parse_int_metric(item.get("views"))
        likes = _parse_int_metric(item.get("likes"))
        comments = _parse_int_metric(item.get("comments"))
        collects = _parse_int_metric(item.get("collects"))
        shares = _parse_int_metric(item.get("shares"))
        duration_s = _parse_duration_s(item.get("duration_s"))
        publish_time = _parse_publish_time(item.get("publish_time"))

        collect_to_like = (
            round(collects / likes, 3) if (collects is not None and likes is not None and likes > 0) else None
        )
        comment_to_like = (
            round(comments / likes, 3) if (comments is not None and likes is not None and likes > 0) else None
        )

        age_days: float | None = None
        if publish_time and ref_dt is not None:
            with contextlib.suppress(ValueError):
                pub_dt = datetime.fromisoformat(publish_time.replace("Z", "+00:00"))
                age_days = round(max(0.0, (ref_dt - pub_dt).total_seconds() / 86400.0), 1)

        rec: dict[str, Any] = {
            **item,
            "video_id": video_id,
            "title": title,
            "desc": desc,
            "publish_time": publish_time,
            "duration_s": duration_s,
            "views": views,
            "likes": likes,
            "comments": comments,
            "collects": collects,
            "shares": shares,
            "collect_to_like_ratio": collect_to_like,
            "comment_to_like_ratio": comment_to_like,
            "hashtags": _extract_hashtags(title, desc, item.get("hashtags")),
            "duration_bucket": _duration_bucket(duration_s),
            "age_days": age_days,
        }
        rec["missing_fields"] = [k for k in _TRACKED_MISSING_KEYS if rec.get(k) is None]
        parsed_rows.append(rec)

    # Choose ONE canonical engagement metric basis at the account/catalog level so units never mix.
    likes_count = sum(1 for row in parsed_rows if row["likes"] is not None and row["likes"] > 0)
    views_count = sum(1 for row in parsed_rows if row["views"] is not None and row["views"] > 0)
    if likes_count >= 3 or (likes_count >= views_count and likes_count > 0):
        account_metric_basis: str | None = "likes"
    elif views_count > 0:
        account_metric_basis = "views"
    else:
        account_metric_basis = None

    primary_values: list[float] = []
    for rec in parsed_rows:
        if account_metric_basis == "likes":
            engagement_primary: int | None = rec["likes"]
        elif account_metric_basis == "views":
            engagement_primary = rec["views"]
        else:
            engagement_primary = None
        rec["engagement_primary"] = engagement_primary
        rec["engagement_basis"] = account_metric_basis
        if engagement_primary is not None:
            primary_values.append(float(engagement_primary))

    median_metric: float | None = None
    if len(primary_values) >= 3:
        med = float(statistics.median(primary_values))
        if med > 0.0:
            median_metric = med

    for rec in parsed_rows:
        ep = rec["engagement_primary"]
        if median_metric is not None and ep is not None:
            score: float | None = round(float(ep) / median_metric, 2)
        else:
            score = None
        rec["outlier_score"] = score
        rec["performance_tier"] = _performance_tier(score)

    return parsed_rows


def _safe_read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, (dict, list)):
            return data
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return None


def _safe_read_json_dict(path: Path) -> dict[str, Any]:
    data = _safe_read_json(path)
    return data if isinstance(data, dict) else {}


def _probe_duration_ffprobe(video_path: Path, ffprobe: str | None) -> float | None:
    if not ffprobe:
        return None
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip():
            return _parse_duration_s(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in mapping and mapping[k] not in (None, ""):
            return mapping[k]
    return None


def _normalize_raw_video_item(raw: dict[str, Any], *, platform_hint: str = "", idx: int = 0) -> dict[str, Any]:
    """Normalize heterogeneous JSON/API video objects (canonical, Douyin, Bilibili, douyin-open-cli)."""
    stats = _as_dict(raw.get("statistics"))
    stat = _as_dict(raw.get("stat"))
    metrics = _as_dict(raw.get("metrics"))
    video_obj = _as_dict(raw.get("video"))

    video_id = str(
        _first_present(raw, "video_id", "aweme_id", "bvid", "item_id", "id", "aid")
        or f"vid_{idx + 1:03d}"
    ).strip()

    title = str(_first_present(raw, "title", "name") or "").strip()
    desc = str(_first_present(raw, "desc", "description", "caption") or "").strip()
    if not title and desc:
        title = desc.splitlines()[0].strip()

    # Duration: prefer explicit duration_s, then duration (detecting Douyin ms inside video.duration).
    duration_s = _parse_duration_s(raw.get("duration_s"))
    if duration_s is None and "duration_ms" in raw:
        ms_val = _parse_duration_s(raw.get("duration_ms"))
        duration_s = round(ms_val / 1000.0, 2) if ms_val is not None else None
    if duration_s is None and raw.get("duration") is not None:
        duration_s = _parse_duration_s(raw.get("duration"), assume_ms_if_large=(platform_hint == "douyin"))
    if duration_s is None and raw.get("length") is not None:
        duration_s = _parse_duration_s(raw.get("length"))
    if duration_s is None and video_obj.get("duration") is not None:
        duration_s = _parse_duration_s(video_obj.get("duration"), assume_ms_if_large=True)

    publish_time = _parse_publish_time(
        _first_present(
            raw,
            "publish_time",
            "published_at",
            "create_time",
            "created_at",
            "pubdate",
            "timestamp",
            "upload_date",
        )
    )

    cover_url = _first_present(raw, "cover_url", "cover", "pic", "thumbnail")
    if not cover_url and isinstance(video_obj.get("cover"), dict):
        url_list = video_obj["cover"].get("url_list") or []
        if url_list:
            cover_url = str(url_list[0])
    if not cover_url and isinstance(video_obj.get("origin_cover"), dict):
        url_list = video_obj["origin_cover"].get("url_list") or []
        if url_list:
            cover_url = str(url_list[0])

    url = str(_first_present(raw, "url", "webpage_url", "share_url", "video_url", "original_source") or "").strip()
    if not url:
        if platform_hint == "douyin" and video_id.isdigit():
            url = f"https://www.douyin.com/video/{video_id}"
        elif platform_hint == "bilibili" and video_id.upper().startswith("BV"):
            url = f"https://www.bilibili.com/video/{video_id}"

    views = _parse_int_metric(
        _first_present(raw, "views", "view_count", "play_count", "play")
        if _first_present(raw, "views", "view_count", "play_count", "play") is not None
        else _first_present(stats, "play_count")
        if stats.get("play_count") not in (None, 0)
        else _first_present(stat, "view")
        if stat.get("view") is not None
        else _first_present(metrics, "views", "play_count")
    )
    likes = _parse_int_metric(
        _first_present(raw, "likes", "like_count", "digg_count")
        if _first_present(raw, "likes", "like_count", "digg_count") is not None
        else _first_present(stats, "digg_count")
        if stats.get("digg_count") is not None
        else _first_present(stat, "like")
        if stat.get("like") is not None
        else _first_present(metrics, "likes", "digg_count")
    )
    comments = _parse_int_metric(
        _first_present(raw, "comments", "comment_count", "comment")
        if _first_present(raw, "comments", "comment_count", "comment") is not None
        else _first_present(stats, "comment_count")
        if stats.get("comment_count") is not None
        else _first_present(stat, "reply")
        if stat.get("reply") is not None
        else _first_present(metrics, "comments", "comment_count")
    )
    collects = _parse_int_metric(
        _first_present(raw, "collects", "collect_count", "favorite_count", "favorites")
        if _first_present(raw, "collects", "collect_count", "favorite_count", "favorites") is not None
        else _first_present(stats, "collect_count")
        if stats.get("collect_count") is not None
        else _first_present(stat, "favorite")
        if stat.get("favorite") is not None
        else _first_present(metrics, "collects", "collect_count")
    )
    shares = _parse_int_metric(
        _first_present(raw, "shares", "share_count", "forward_count")
        if _first_present(raw, "shares", "share_count", "forward_count") is not None
        else _first_present(stats, "share_count")
        if stats.get("share_count") is not None
        else _first_present(stat, "share")
        if stat.get("share") is not None
        else _first_present(metrics, "shares", "share_count")
    )

    # Douyin web post API commonly returns `play_count: 0` when public views are hidden.
    if platform_hint == "douyin" and views == 0 and likes is not None:
        views = None

    out: dict[str, Any] = {
        "video_id": video_id,
        "title": title,
        "desc": desc,
        "publish_time": publish_time,
        "duration_s": duration_s,
        "cover_url": str(cover_url) if cover_url else None,
        "url": url or None,
        "views": views,
        "likes": likes,
        "comments": comments,
        "collects": collects,
        "shares": shares,
        "hashtags": raw.get("hashtags") or raw.get("text_extra"),
    }
    if raw.get("local_run_dir"):
        out["local_run_dir"] = str(raw["local_run_dir"])
    if raw.get("local_video_path"):
        out["local_video_path"] = str(raw["local_video_path"])
    return out


def _is_studio_run_dir(subdir: Path) -> bool:
    if not subdir.is_dir():
        return False
    agent_dir = subdir / "agent"
    markers = (
        agent_dir / "structure_blueprint.json",
        agent_dir / "performance_timeline.json",
        agent_dir / "assets_manifest.json",
        subdir / "asset_pack.json",
        subdir / "breakdown_tasks.json",
        subdir / "platform_meta.json",
    )
    return any(m.is_file() for m in markers)


def _scan_run_subdir(subdir: Path, idx: int) -> dict[str, Any]:
    agent_dir = subdir / "agent"
    v2_struct = _safe_read_json_dict(agent_dir / "structure_blueprint.json")
    v2_perf = _safe_read_json_dict(agent_dir / "performance_timeline.json")
    v2_assets = _safe_read_json_dict(agent_dir / "assets_manifest.json")
    v1_pack = _safe_read_json_dict(subdir / "asset_pack.json")
    v1_tasks = _safe_read_json_dict(subdir / "breakdown_tasks.json")
    pmeta = _safe_read_json_dict(subdir / "platform_meta.json")

    v2_env = (
        _as_dict(v2_struct.get("run_envelope"))
        or _as_dict(v2_perf.get("run_envelope"))
        or _as_dict(v2_assets.get("run_envelope"))
    )
    v2_assets_run = _as_dict(v2_assets.get("run"))
    v2_rhythm = _as_dict(v2_perf.get("rhythm_tracks_v2"))
    v1_ingest = _as_dict(v1_pack.get("ingest"))
    v1_pacing = _as_dict(v1_pack.get("pacing_profile"))
    v1_tmeta = _as_dict(v1_tasks.get("meta"))

    video_id = str(
        _first_present(pmeta, "video_id", "aweme_id", "bvid", "id")
        or _first_present(v2_struct, "media_id", "run_id")
        or _first_present(v2_perf, "media_id", "run_id")
        or _first_present(v2_env, "media_id", "run_id")
        or subdir.name
    ).strip()

    title = str(
        _first_present(pmeta, "title", "desc")
        or _first_present(v2_struct, "title")
        or _first_present(v2_perf, "title")
        or _first_present(v2_assets, "title")
        or _first_present(v2_env, "title")
        or _first_present(v2_assets_run, "title")
        or _first_present(v1_tmeta, "title")
        or subdir.name
    ).strip()

    duration_s = _parse_duration_s(
        _first_present(pmeta, "duration_s", "duration")
        or _first_present(v2_perf, "duration_s")
        or _first_present(v2_struct, "duration_s")
        or _first_present(v2_assets, "duration_s")
        or _first_present(v2_env, "duration_s")
        or _first_present(v2_rhythm, "duration")
        or _first_present(v2_assets_run, "duration_s")
        or _first_present(v1_tmeta, "duration_s")
        or _first_present(v1_pacing, "total_duration")
        or _first_present(v1_ingest, "duration")
    )

    url = str(
        _first_present(pmeta, "url", "webpage_url", "share_url")
        or _first_present(v2_struct, "original_source")
        or _first_present(v2_env, "original_source")
        or _first_present(v1_tmeta, "original_source")
        or _first_present(v1_ingest, "original_source")
        or ""
    ).strip()

    merged: dict[str, Any] = dict(pmeta)
    merged["video_id"] = video_id
    merged["title"] = title
    merged["duration_s"] = duration_s
    if url:
        merged["url"] = url
    merged["local_run_dir"] = subdir.as_posix()

    item = _normalize_raw_video_item(merged, idx=idx)
    item["has_v2_agent"] = bool(v2_struct or v2_perf or v2_assets)
    item["has_v1_pack"] = bool(v1_pack or v1_tasks)
    return item


def _scrape_local_dir(
    root: Path,
    *,
    max_videos: int,
    account_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], bool]:
    warnings: list[str] = []
    acc_meta = _safe_read_json_dict(root / "account_meta.json")
    raw_items: list[dict[str, Any]] = []

    subdirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
    run_dirs = [d for d in subdirs if _is_studio_run_dir(d)]
    for idx, rdir in enumerate(run_dirs):
        raw_items.append(_scan_run_subdir(rdir, idx=idx))

    # Also support scanning top-level raw video files alongside or without run subdirectories.
    ffprobe = shutil.which("ffprobe")
    video_files = sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _VIDEO_EXTS),
        key=lambda p: p.name.lower(),
    )
    if video_files and not ffprobe:
        warnings.append("ffprobe not found on PATH; duration_s could not be probed for raw local video files.")

    for vfile in video_files:
        dur = _probe_duration_ffprobe(vfile, ffprobe)
        raw_items.append(
            {
                "video_id": vfile.stem,
                "title": vfile.stem,
                "desc": "",
                "publish_time": None,
                "duration_s": dur,
                "cover_url": None,
                "url": None,
                "views": None,
                "likes": None,
                "comments": None,
                "collects": None,
                "shares": None,
                "local_video_path": vfile.as_posix(),
            }
        )

    if not raw_items:
        warnings.append(
            f"No Video-REA-Studio run subdirectories or raw video files found under {root.as_posix()}."
        )

    total_found = len(raw_items)
    sliced = raw_items[: max(1, int(max_videos))]
    is_partial = total_found > len(sliced)
    if is_partial:
        warnings.append(f"Local directory contained {total_found} videos; truncated to max_videos={max_videos}.")

    account = {
        "id": str(acc_meta.get("id") or root.name),
        "nickname": str(account_name or acc_meta.get("nickname") or acc_meta.get("name") or root.name),
        "bio": str(acc_meta.get("bio") or acc_meta.get("signature") or ""),
        "followers": _parse_int_metric(acc_meta.get("followers")),
        "total_likes": _parse_int_metric(acc_meta.get("total_likes")),
        "video_count_declared": _parse_int_metric(acc_meta.get("video_count_declared")) or total_found,
    }
    return account, sliced, warnings, is_partial


def _scrape_manifest_json(
    manifest_path: Path,
    *,
    max_videos: int,
    account_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], bool]:
    warnings: list[str] = []
    data = _safe_read_json(manifest_path)
    if data is None:
        raise ValueError(f"Failed to parse JSON manifest: {manifest_path}")

    acc_src: dict[str, Any] = {}
    raw_list: list[Any] = []
    platform_hint = ""

    if isinstance(data, list):
        raw_list = data
    elif isinstance(data, dict):
        platform_hint = str(data.get("platform") or "").lower().strip()
        for k in ("account", "user", "author", "profile", "creator"):
            if isinstance(data.get(k), dict):
                acc_src = data[k]
                break
        if isinstance(data.get("data"), dict):
            sub_data = data["data"]
            if not acc_src:
                for k in ("account", "user", "author", "profile"):
                    if isinstance(sub_data.get(k), dict):
                        acc_src = sub_data[k]
                        break
            for lk in ("items", "videos", "aweme_list", "list", "vlist"):
                if isinstance(sub_data.get(lk), list):
                    raw_list = sub_data[lk]
                    break
        if not raw_list:
            for lk in ("items", "videos", "aweme_list", "list", "vlist", "entries"):
                if isinstance(data.get(lk), list):
                    raw_list = data[lk]
                    break

    if not platform_hint and raw_list and isinstance(raw_list[0], dict):
        if "aweme_id" in raw_list[0] or "digg_count" in raw_list[0]:
            platform_hint = "douyin"
        elif "bvid" in raw_list[0]:
            platform_hint = "bilibili"

    normalized_items = [
        _normalize_raw_video_item(row, platform_hint=platform_hint, idx=idx)
        for idx, row in enumerate(raw_list)
        if isinstance(row, dict)
    ]

    total_found = len(normalized_items)
    sliced = normalized_items[: max(1, int(max_videos))]
    declared = _parse_int_metric(
        _first_present(acc_src, "video_count_declared", "aweme_count", "video_count")
    )
    is_partial = (total_found > len(sliced)) or (declared is not None and declared > len(sliced))
    if total_found > len(sliced):
        warnings.append(f"Manifest contained {total_found} videos; truncated to max_videos={max_videos}.")

    account = {
        "id": str(
            _first_present(acc_src, "id", "sec_uid", "uid", "mid", "account_id") or manifest_path.stem
        ),
        "nickname": str(
            account_name
            or _first_present(acc_src, "nickname", "name", "uploader", "unique_id")
            or manifest_path.stem
        ),
        "bio": str(_first_present(acc_src, "bio", "signature", "description") or ""),
        "followers": _parse_int_metric(_first_present(acc_src, "followers", "follower_count", "fans")),
        "total_likes": _parse_int_metric(
            _first_present(acc_src, "total_likes", "total_favorited", "likes")
        ),
        "video_count_declared": declared if declared is not None else total_found,
    }
    return account, sliced, warnings, is_partial


def _launch_douyin_context(pw: Any, profile_dir: Path, *, headless: bool) -> Any:
    last_exc: Exception | None = None
    for ch in ("msedge", "chrome", None):
        kwargs: dict[str, Any] = {
            "user_data_dir": str(profile_dir),
            "headless": bool(headless),
            "viewport": {"width": 1366, "height": 900},
            "locale": "zh-CN",
        }
        if ch is not None:
            kwargs["channel"] = ch
        try:
            return pw.chromium.launch_persistent_context(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue
    raise RuntimeError(f"Failed to launch persistent Playwright browser for Douyin: {last_exc}")


def _scrape_douyin_account(
    source: str,
    *,
    max_videos: int,
    headless: bool,
    account_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], bool]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "playwright is required to scrape Douyin accounts (`pip install playwright`)."
        ) from exc

    profile_dir = default_profile_dir("douyin")
    cookies_out = default_cookies_path("douyin")
    url = source if source.startswith(("http://", "https://")) else f"https://{source}"

    # Quick check whether profile has any saved session state at all.
    has_profile_state = any(profile_dir.iterdir()) if profile_dir.is_dir() else False
    if not has_profile_state and not cookies_out.is_file():
        raise RuntimeError(
            "Douyin persistent login session not found. Run `rea-studio login douyin` first, then retry."
        )

    profile_holder: dict[str, Any] = {}
    items_by_id: dict[str, dict[str, Any]] = {}
    state = {"has_more": True, "post_responses": 0}
    warnings: list[str] = []

    with sync_playwright() as pw:
        context = _launch_douyin_context(pw, profile_dir, headless=headless)
        try:
            page = context.pages[0] if context.pages else context.new_page()

            def _on_response(resp: Any) -> None:
                r_url = str(resp.url)
                if "aweme/v1/web/user/profile/other" in r_url:
                    with contextlib.suppress(Exception):
                        body = resp.json()
                        if isinstance(body, dict) and isinstance(body.get("user"), dict):
                            profile_holder.update(body["user"])
                elif "aweme/v1/web/aweme/post" in r_url:
                    with contextlib.suppress(Exception):
                        body = resp.json()
                        if isinstance(body, dict):
                            state["post_responses"] = int(state["post_responses"]) + 1
                            if "has_more" in body:
                                state["has_more"] = bool(body.get("has_more"))
                            for aweme in body.get("aweme_list") or []:
                                if not isinstance(aweme, dict):
                                    continue
                                norm = _normalize_raw_video_item(
                                    aweme, platform_hint="douyin", idx=len(items_by_id)
                                )
                                vid = str(norm["video_id"])
                                if vid not in items_by_id:
                                    items_by_id[vid] = norm
                                if not profile_holder and isinstance(aweme.get("author"), dict):
                                    profile_holder.update(aweme["author"])

            page.on("response", _on_response)
            page.goto(url, wait_until="domcontentloaded", timeout=35_000)

            deadline = time.monotonic() + 75.0
            stagnant = 0
            last_count = 0
            while time.monotonic() < deadline and len(items_by_id) < max_videos:
                with contextlib.suppress(Exception):
                    page.wait_for_timeout(1600)
                cur_count = len(items_by_id)
                if cur_count >= max_videos:
                    break
                if state["post_responses"] > 0 and not state["has_more"]:
                    break
                if cur_count == last_count:
                    stagnant += 1
                    if stagnant >= 6:
                        break
                else:
                    stagnant = 0
                    last_count = cur_count
                with contextlib.suppress(Exception):
                    page.evaluate("() => window.scrollBy(0, 1400)")

            with contextlib.suppress(Exception):
                cur_cookies = context.cookies()
                if cur_cookies:
                    write_cookies_file(cur_cookies, cookies_out)
        finally:
            with contextlib.suppress(Exception):
                context.close()

    if not items_by_id and not profile_holder:
        raise RuntimeError(
            "Could not capture Douyin account profile or posts (login session expired or verification required). "
            "Run `rea-studio login douyin` first, then retry."
        )

    collected = list(items_by_id.values())[: max(1, int(max_videos))]
    declared = _parse_int_metric(profile_holder.get("aweme_count"))
    is_partial = bool(
        (declared is not None and declared > len(collected))
        or (len(collected) >= max_videos and state["has_more"])
    )
    if not items_by_id:
        warnings.append("Douyin profile loaded, but zero public posts were returned (account may be private/empty).")

    account = {
        "id": str(profile_holder.get("sec_uid") or profile_holder.get("uid") or source),
        "nickname": str(account_name or profile_holder.get("nickname") or "Douyin Creator"),
        "bio": str(profile_holder.get("signature") or ""),
        "followers": _parse_int_metric(profile_holder.get("follower_count")),
        "total_likes": _parse_int_metric(profile_holder.get("total_favorited")),
        "video_count_declared": declared,
    }
    return account, collected, warnings, is_partial


def _scrape_bilibili_account(
    source: str,
    *,
    max_videos: int,
    account_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], bool]:
    yt_dlp = resolve_yt_dlp()
    if not yt_dlp:
        raise RuntimeError(
            "yt-dlp was not found on PATH or in .venv. Install yt-dlp to scrape Bilibili accounts."
        )

    url = source if source.startswith(("http://", "https://")) else f"https://{source}"
    cmd = [
        yt_dlp,
        "--no-update",
        "--flat-playlist",
        "--dump-single-json",
        "--playlist-end",
        str(max(1, int(max_videos))),
        "--proxy",
        "",
    ]
    cookies_file = default_cookies_path("bilibili")
    warnings: list[str] = []
    if cookies_file.is_file() and cookies_file.stat().st_size > 80:
        cmd.extend(["--cookies", str(cookies_file)])
    else:
        warnings.append(
            "No cached Bilibili cookies found (`rea-studio login bilibili`); "
            "some space pages may return partial or rate-limited metadata."
        )
    cmd.append(url)

    env = dict(os.environ)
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
        timeout=120,
    )
    if res.returncode != 0 or not (res.stdout or "").strip():
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-4:]
        raise RuntimeError("yt-dlp Bilibili catalog scrape failed: " + (" | ".join(tail) or "unknown error"))

    try:
        payload = json.loads(res.stdout.lstrip("\ufeff"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"yt-dlp returned invalid JSON for Bilibili catalog: {exc}") from exc

    entries = payload.get("entries") if isinstance(payload, dict) else []
    if not isinstance(entries, list):
        entries = []

    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries[: max(1, int(max_videos))]):
        if not isinstance(entry, dict):
            continue
        norm = _normalize_raw_video_item(entry, platform_hint="bilibili", idx=idx)
        items.append(norm)

    declared = _parse_int_metric(
        payload.get("playlist_count") if isinstance(payload, dict) else None
    )
    is_partial = bool(
        (declared is not None and declared > len(items))
        or (len(items) >= max_videos)
    )
    pdict = payload if isinstance(payload, dict) else {}
    account = {
        "id": str(_first_present(pdict, "uploader_id", "channel_id", "id") or url),
        "nickname": str(
            account_name or _first_present(pdict, "uploader", "channel", "title") or "Bilibili Creator"
        ),
        "bio": str(pdict.get("description") or ""),
        "followers": _parse_int_metric(pdict.get("channel_follower_count")),
        "total_likes": None,
        "video_count_declared": declared,
    }
    return account, items, warnings, is_partial


def scrape_account_catalog(
    source: str,
    *,
    max_videos: int = 50,
    headless: bool = True,
    account_name: str = "",
) -> dict[str, Any]:
    """Fetch and normalize an account video catalog across local_dir, manifest_json, douyin, or bilibili."""
    platform = detect_account_platform(source)
    as_of = utc_now_iso()
    cap = max(1, int(max_videos))

    if platform == "local_dir":
        root = Path(source).expanduser().resolve()
        account, raw_items, warnings, is_partial = _scrape_local_dir(
            root, max_videos=cap, account_name=account_name
        )
    elif platform == "manifest_json":
        mpath = Path(source).expanduser().resolve()
        account, raw_items, warnings, is_partial = _scrape_manifest_json(
            mpath, max_videos=cap, account_name=account_name
        )
    elif platform == "douyin":
        account, raw_items, warnings, is_partial = _scrape_douyin_account(
            source, max_videos=cap, headless=headless, account_name=account_name
        )
    elif platform == "bilibili":
        account, raw_items, warnings, is_partial = _scrape_bilibili_account(
            source, max_videos=cap, account_name=account_name
        )
    else:
        raise ValueError(f"Unsupported platform: {platform}")

    enriched = compute_catalog_metrics(raw_items, as_of_iso=as_of)
    with_primary = sum(1 for it in enriched if it.get("engagement_primary") is not None)
    coverage_ratio = round(with_primary / len(enriched), 3) if enriched else 0.0
    account_metric_basis: str | None = (
        enriched[0].get("engagement_basis") if enriched else None
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "as_of": as_of,
        "platform": platform,
        "source": str(source),
        "account": account,
        "engagement_basis": account_metric_basis,
        "coverage": {
            "fetched_count": len(enriched),
            "max_requested": cap,
            "metrics_coverage_ratio": coverage_ratio,
            "engagement_basis": account_metric_basis,
            "is_partial": bool(is_partial),
        },
        "items": enriched,
        "warnings": warnings,
    }
