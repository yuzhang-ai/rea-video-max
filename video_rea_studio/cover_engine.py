"""Video Cover / Thumbnail Forensics Engine (作品封面维度) for Video-REA-Studio v2.0.

Strictly separates deterministic pixel/composition measurements (`〔工具测量〕`)
from multimodal editorial judgments (`〔Agent 判断〕`), supports offline local covers,
first-frame fallbacks, and safe direct-CDN downloads for Douyin/Bilibili covers,
synthesizes cross-video Cover DNA with strict denominators & counterexamples,
and renders both a 1800px dark editorial Cover Wall Sheet and an Agent Markdown brief.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import statistics
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from video_rea_studio.config import resolve_chinese_font
from video_rea_studio.v2_schema import (
    SCHEMA_VERSION,
    normalize_rights_status,
    relative_posix,
    utc_now_iso,
)
from video_rea_studio.visuals import load_font

_MAX_ANALYSIS_SIDE = 360
_MAX_COVER_BYTES = 15 * 1024 * 1024
_CUSTOM_COVER_SIM_THRESHOLD = 0.78
_GRAD_ENERGY_NORM_DENOM = 45.0

_DIRECT_CDN_SUFFIXES: tuple[str, ...] = (
    "douyinpic.com",
    "byteimg.com",
    "hdslb.com",
    "douyin.com",
    "iesdouyin.com",
    "bilibili.com",
    "toutiaoimg.com",
    "snssdk.com",
)
_DOUYIN_CDN_SUFFIXES: tuple[str, ...] = (
    "douyinpic.com",
    "byteimg.com",
    "douyin.com",
    "iesdouyin.com",
    "toutiaoimg.com",
    "snssdk.com",
)
_BILIBILI_CDN_SUFFIXES: tuple[str, ...] = (
    "hdslb.com",
    "bilibili.com",
    "b23.tv",
)

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

_ORIENTATION_ZH: dict[str, str] = {
    "vertical_9_16": "竖屏 9:16",
    "landscape_16_9": "横屏 16:9",
    "square_1_1": "方图 1:1",
}

_THEME_ZH: dict[str, str] = {
    "dark_bg": "暗底",
    "mid_tone": "中调",
    "light_bg": "亮底",
}

_FOCAL_ZONE_ZH: dict[str, str] = {
    "upper_third": "上 1/3 区",
    "center": "居中区",
    "lower_third": "下 1/3 区",
}

_TIER_BADGE: dict[str, tuple[str, str, str]] = {
    # tier -> (short_zh, fill_hex, text_hex)
    "viral_outlier": ("爆款", "#e11d48", "#ffffff"),
    "above_median": ("高于中位", "#7c3aed", "#ffffff"),
    "baseline": ("基线", "#0284c7", "#ffffff"),
    "underperform": ("低于基线", "#475569", "#f8fafc"),
    "unscored": ("无指标", "#334155", "#cbd5e1"),
}

_TIER_ORDER: dict[str, int] = {
    "viral_outlier": 0,
    "above_median": 1,
    "baseline": 2,
    "underperform": 3,
    "unscored": 4,
}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _median_or_none(vals: list[float], *, ndigits: int = 3) -> float | None:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return None
    return round(float(statistics.median(clean)), ndigits)


def _mean_or_none(vals: list[float], *, ndigits: int = 3) -> float | None:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return None
    return round(sum(clean) / len(clean), ndigits)


def _host_matches(host: str, suffixes: tuple[str, ...]) -> bool:
    h = host.lower().strip().rstrip(".")
    return any(h == s or h.endswith(f".{s}") for s in suffixes)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, round(r)))
    gi = max(0, min(255, round(g)))
    bi = max(0, min(255, round(b)))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    cleaned = hx.strip().lstrip("#")
    if len(cleaned) != 6:
        return 0, 0, 0
    return int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)


def _infer_tier(outlier_score: float | None, declared_tier: str) -> str:
    tier = str(declared_tier or "").strip()
    if tier in _TIER_ORDER and tier != "unscored":
        return tier
    if outlier_score is None:
        return "unscored"
    if outlier_score >= 2.0:
        return "viral_outlier"
    if outlier_score >= 1.2:
        return "above_median"
    if outlier_score >= 0.6:
        return "baseline"
    return "underperform"


def _md_escape(text: Any) -> str:
    cleaned = " ".join(str(text or "").split())
    return cleaned.replace("|", "\\|")


def _open_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as raw:
        transposed = ImageOps.exif_transpose(raw)
        if transposed.mode in ("RGBA", "LA") or (
            transposed.mode == "P" and "transparency" in transposed.info
        ):
            rgba = transposed.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (15, 23, 42, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        return transposed.convert("RGB")


def _extract_dominant_palette(
    arr_rgb: np.ndarray,
    *,
    top_k: int = 4,
    merge_tol: float = 36.0,
) -> list[dict[str, Any]]:
    """Quantize RGB array into 16-width bins and greedily merge nearby color centroids."""
    flat = arr_rgb.reshape(-1, 3).astype(np.float32)
    total_px = int(flat.shape[0])
    if total_px <= 0:
        return []

    q = np.clip((flat // 16.0).astype(np.int32), 0, 15)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)

    counts_f = counts.astype(np.float64)
    mean_r = np.bincount(inv, weights=flat[:, 0].astype(np.float64)) / counts_f
    mean_g = np.bincount(inv, weights=flat[:, 1].astype(np.float64)) / counts_f
    mean_b = np.bincount(inv, weights=flat[:, 2].astype(np.float64)) / counts_f

    order = np.argsort(-counts)
    # List of [count, sum_r, sum_g, sum_b]
    clusters: list[list[float]] = []
    tol_sq = merge_tol * merge_tol

    for idx in order[:512]:
        c = float(counts[idx])
        r = float(mean_r[idx])
        g = float(mean_g[idx])
        b = float(mean_b[idx])
        best_cluster: list[float] | None = None
        best_dist_sq = tol_sq + 1.0
        for cl in clusters:
            cc = cl[0]
            dr = r - (cl[1] / cc)
            dg = g - (cl[2] / cc)
            db = b - (cl[3] / cc)
            dist_sq = dr * dr + dg * dg + db * db
            if dist_sq <= tol_sq and dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                best_cluster = cl
        if best_cluster is not None:
            best_cluster[0] += c
            best_cluster[1] += r * c
            best_cluster[2] += g * c
            best_cluster[3] += b * c
        else:
            clusters.append([c, r * c, g * c, b * c])

    clusters.sort(key=lambda cl: -cl[0])
    out: list[dict[str, Any]] = []
    for cl in clusters[:top_k]:
        cc = cl[0]
        if cc <= 0:
            continue
        out.append(
            {
                "hex": _rgb_to_hex(cl[1] / cc, cl[2] / cc, cl[3] / cc),
                "share": round(cc / float(total_px), 3),
            }
        )
    return out


def _compute_rgb_cosine_similarity(img_a: Image.Image, img_b: Image.Image, *, size: int = 32) -> float:
    """Compute 32x32 centered normalized RGB cosine similarity clamped to [0.0, 1.0].

    Centering RGB into [-1, 1] (`rgb / 127.5 - 1.0`) prevents unrelated uniform dark vs
    bright covers from falsely scoring ~1.0 under uncentered positive-orthant cosine.
    Two unrelated random covers average ~0.0 (chance baseline).
    """
    a_small = np.asarray(img_a.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    b_small = np.asarray(img_b.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    if float(np.max(np.abs(a_small - b_small))) < 1e-3:
        return 1.0

    va = (a_small / 127.5 - 1.0).reshape(-1)
    vb = (b_small / 127.5 - 1.0).reshape(-1)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a < 1e-4 and norm_b < 1e-4:
        return 1.0
    if norm_a < 1e-4 or norm_b < 1e-4:
        return 0.0

    cos = float(np.dot(va, vb) / (norm_a * norm_b))
    return round(max(0.0, min(1.0, cos)), 4)


def safe_cover_filename(video_id_or_url: str) -> str:
    """Return a deterministic, path-traversal-safe single-segment filename (`cov_<sha256[:12]>.jpg`)."""
    seed = str(video_id_or_url or "").strip() or "unknown"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"cov_{digest}.jpg"


def analyze_cover_image(
    image_path: Path,
    *,
    first_frame_path: Path | None = None,
    video_id: str = "",
    title: str = "",
    cover_url: str = "",
    outlier_score: float | None = None,
    performance_tier: str = "unscored",
) -> dict[str, Any]:
    """Run deterministic `〔工具测量〕` visual forensics on a single cover image."""
    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Cover image not found: {img_path}")

    rgb_img = _open_rgb_image(img_path)
    orig_w, orig_h = rgb_img.size
    aspect_ratio = round(orig_w / max(1, orig_h), 3)
    if aspect_ratio < 0.85:
        orientation = "vertical_9_16"
    elif aspect_ratio > 1.2:
        orientation = "landscape_16_9"
    else:
        orientation = "square_1_1"

    # Resize down to <=360px on the longest side for fast, stable numpy forensics.
    max_side = max(orig_w, orig_h)
    if max_side > _MAX_ANALYSIS_SIDE:
        scale = _MAX_ANALYSIS_SIDE / float(max_side)
        rw = max(1, round(orig_w * scale))
        rh = max(1, round(orig_h * scale))
        work_img = rgb_img.resize((rw, rh), Image.Resampling.BILINEAR)
    else:
        work_img = rgb_img

    arr = np.asarray(work_img, dtype=np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    luma_mean = round(float(np.mean(luma)), 2)
    luma_p10_raw = float(np.percentile(luma, 10))
    luma_p90_raw = float(np.percentile(luma, 90))
    luma_p10 = round(luma_p10_raw, 2)
    luma_p90 = round(luma_p90_raw, 2)
    luma_contrast = round(max(0.0, luma_p90_raw - luma_p10_raw), 2)

    if luma_mean < 92.0:
        theme = "dark_bg"
    elif luma_mean > 165.0:
        theme = "light_bg"
    else:
        theme = "mid_tone"

    rgb01 = arr / 255.0
    cmax = np.max(rgb01, axis=2)
    cmin = np.min(rgb01, axis=2)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    saturation_mean = round(float(np.mean(sat)), 3)
    accent_pop_ratio = round(float(np.mean((sat >= 0.55) & (cmax >= 0.45))), 4)

    dominant_palette = _extract_dominant_palette(arr, top_k=4)

    # Edge gradient energy (|dx| + |dy|), visual clutter, focal point, and title-band energies.
    ah, aw = luma.shape
    if ah >= 2 and aw >= 2:
        dx = np.abs(luma[:-1, 1:] - luma[:-1, :-1])
        dy = np.abs(luma[1:, :-1] - luma[:-1, :-1])
        grad = dx + dy
        mean_grad = float(np.mean(grad))
        visual_clutter = round(min(100.0, (mean_grad / _GRAD_ENERGY_NORM_DENOM) * 100.0), 2)

        gh, gw = grad.shape
        total_energy = float(np.sum(grad))
        if total_energy > 1e-6:
            xs = (np.arange(gw, dtype=np.float32) + 0.5) / float(gw)
            ys = (np.arange(gh, dtype=np.float32) + 0.5) / float(gh)
            fx = float(np.sum(grad * xs[None, :]) / total_energy)
            fy = float(np.sum(grad * ys[:, None]) / total_energy)
        else:
            fx, fy = 0.5, 0.5
        fx = round(max(0.0, min(1.0, fx)), 3)
        fy = round(max(0.0, min(1.0, fy)), 3)

        top_end = max(1, round(gh * 0.30))
        mid_start = min(gh - 1, max(0, round(gh * 0.30)))
        mid_end = max(mid_start + 1, min(gh, round(gh * 0.70)))
        upper_grad_mean = float(np.mean(grad[:top_end, :]))
        center_grad_mean = float(np.mean(grad[mid_start:mid_end, :]))
        upper_text_band_energy = round(
            min(100.0, (upper_grad_mean / _GRAD_ENERGY_NORM_DENOM) * 100.0), 2
        )
        center_text_band_energy = round(
            min(100.0, (center_grad_mean / _GRAD_ENERGY_NORM_DENOM) * 100.0), 2
        )
    else:
        visual_clutter = 0.0
        fx, fy = 0.5, 0.5
        upper_text_band_energy = 0.0
        center_text_band_energy = 0.0

    if fy < (1.0 / 3.0):
        focal_zone = "upper_third"
    elif fy > (2.0 / 3.0):
        focal_zone = "lower_third"
    else:
        focal_zone = "center"

    # Optional cover-vs-first-frame similarity comparison.
    cover_vs_first_frame_sim: float | None = None
    is_custom_cover_likely: bool | None = None
    custom_cover_inference_label: str | None = None
    if first_frame_path is not None:
        ff_path = Path(first_frame_path)
        if ff_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                ff_img = _open_rgb_image(ff_path)
                sim = _compute_rgb_cosine_similarity(rgb_img, ff_img, size=32)
                cover_vs_first_frame_sim = sim
                is_custom_cover_likely = bool(sim < _CUSTOM_COVER_SIM_THRESHOLD)
                custom_cover_inference_label = "〔工具测量 · 相似度推断〕"

    score_val = _safe_float(outlier_score)
    tier_val = _infer_tier(score_val, performance_tier)

    return {
        "video_id": str(video_id or ""),
        "title": str(title or ""),
        "cover_url": str(cover_url or ""),
        "outlier_score": score_val,
        "performance_tier": tier_val,
        "source": "tool_measured",
        "rights_status": normalize_rights_status("unknown"),
        "local_path": img_path.as_posix(),
        "width": int(orig_w),
        "height": int(orig_h),
        "aspect_ratio": aspect_ratio,
        "orientation": orientation,
        "luma_mean": luma_mean,
        "luma_p10": luma_p10,
        "luma_p90": luma_p90,
        "luma_contrast": luma_contrast,
        "saturation_mean": saturation_mean,
        "theme": theme,
        "accent_pop_ratio": accent_pop_ratio,
        "dominant_palette": dominant_palette,
        "visual_clutter": visual_clutter,
        "focal_point": {"x": fx, "y": fy},
        "focal_zone": focal_zone,
        "upper_text_band_energy": upper_text_band_energy,
        "center_text_band_energy": center_text_band_energy,
        "cover_vs_first_frame_sim": cover_vs_first_frame_sim,
        "cover_vs_first_frame_chance_baseline": 0.0 if cover_vs_first_frame_sim is not None else None,
        "is_custom_cover_likely": is_custom_cover_likely,
        "custom_cover_inference_label": custom_cover_inference_label,
        "agent_judgment": {
            "source": "agent_judgment",
            "reviewed": False,
            "has_human_face": None,
            "cover_text_verbatim": "",
            "cover_formula": "",
            "ctr_hook_mechanism": "",
            "visual_hierarchy_note": "",
        },
    }


def download_cover_image(
    url: str,
    dest_path: Path,
    *,
    timeout_s: float = 12.0,
) -> Path | None:
    """Safely download and verify a cover image, saving a clean JPEG at `dest_path`."""
    raw_url = str(url or "").strip()
    if not raw_url:
        return None
    if raw_url.startswith("//"):
        raw_url = f"https:{raw_url}"

    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return None

    if _host_matches(host, _DOUYIN_CDN_SUFFIXES):
        referer = "https://www.douyin.com/"
    elif _host_matches(host, _BILIBILI_CDN_SUFFIXES):
        referer = "https://www.bilibili.com/"
    else:
        referer = f"{parsed.scheme}://{parsed.netloc}/"

    headers = {
        "User-Agent": _BROWSER_UA,
        "Referer": referer,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    req = urllib.request.Request(raw_url, headers=headers)

    # Bypass local proxy for domestic Douyin/Bilibili CDN hosts.
    if _host_matches(host, _DIRECT_CDN_SUFFIXES):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        opener = urllib.request.build_opener()

    try:
        with opener.open(req, timeout=max(1.0, float(timeout_s))) as resp:
            status = getattr(resp, "status", 200)
            if isinstance(status, int) and status >= 400:
                return None
            payload = resp.read(_MAX_COVER_BYTES + 1)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        return None

    if not payload or len(payload) > _MAX_COVER_BYTES:
        return None

    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(payload)) as decoded:
            transposed = ImageOps.exif_transpose(decoded)
            if transposed.mode in ("RGBA", "LA") or (
                transposed.mode == "P" and "transparency" in transposed.info
            ):
                rgba = transposed.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (15, 23, 42, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = transposed.convert("RGB")
            out = Path(dest_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(out, format="JPEG", quality=92, optimize=True)
            return out
    except (OSError, ValueError):
        return None


def _select_prioritized_items(items: list[dict[str, Any]], max_covers: int) -> list[dict[str, Any]]:
    """Select up to `max_covers` items prioritizing hits while preserving baseline representation."""
    limit = max(0, int(max_covers))
    if limit <= 0 or not items:
        return []

    deduped: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(items):
        if not isinstance(raw, dict):
            continue
        vid = str(raw.get("video_id") or raw.get("id") or f"vid_{idx + 1:03d}").strip()
        if vid in seen_ids:
            continue
        seen_ids.add(vid)
        item_copy = dict(raw)
        item_copy["video_id"] = vid
        score = _safe_float(item_copy.get("outlier_score"))
        item_copy["outlier_score"] = score
        item_copy["performance_tier"] = _infer_tier(score, str(item_copy.get("performance_tier") or ""))
        deduped.append(item_copy)

    viral = [it for it in deduped if it["performance_tier"] == "viral_outlier"]
    above = [it for it in deduped if it["performance_tier"] == "above_median"]
    baseline = [it for it in deduped if it["performance_tier"] == "baseline"]
    under = [it for it in deduped if it["performance_tier"] == "underperform"]
    unscored = [it for it in deduped if it["performance_tier"] == "unscored"]

    viral.sort(
        key=lambda it: (
            -(_safe_float(it.get("outlier_score")) or 0.0),
            -(_safe_float(it.get("engagement_primary")) or 0.0),
            str(it["video_id"]),
        )
    )
    above.sort(
        key=lambda it: (
            -(_safe_float(it.get("outlier_score")) or 0.0),
            -(_safe_float(it.get("engagement_primary")) or 0.0),
            str(it["video_id"]),
        )
    )
    baseline.sort(
        key=lambda it: (
            abs((_safe_float(it.get("outlier_score")) or 1.0) - 1.0),
            str(it["video_id"]),
        )
    )
    under.sort(
        key=lambda it: (
            _safe_float(it.get("outlier_score")) or 0.0,
            str(it["video_id"]),
        )
    )

    # Interleave baseline & underperform evenly so controls span the lower tiers.
    low_interleaved: list[dict[str, Any]] = []
    max_low = max(len(baseline), len(under))
    for i in range(max_low):
        if i < len(baseline):
            low_interleaved.append(baseline[i])
        if i < len(under):
            low_interleaved.append(under[i])

    if len(deduped) <= limit:
        chosen = [*viral, *above, *low_interleaved, *unscored]
    else:
        chosen = []
        chosen_ids: set[str] = set()

        def _take(pool: list[dict[str, Any]], cap: int) -> None:
            added = 0
            for it in pool:
                if added >= cap or len(chosen) >= limit:
                    break
                vid = str(it["video_id"])
                if vid in chosen_ids:
                    continue
                chosen_ids.add(vid)
                chosen.append(it)
                added += 1

        # Reserve slots for baseline/underperform controls when available so both hits and baselines appear.
        min_low_quota = min(len(low_interleaved), max(2, limit // 3)) if low_interleaved else 0
        viral_cap = max(1, limit - min_low_quota) if (viral and min_low_quota > 0) else limit
        _take(viral, viral_cap)

        above_cap = max(0, limit - len(chosen) - min_low_quota)
        _take(above, above_cap)

        _take(low_interleaved, limit - len(chosen))
        # Backfill any unused slots in priority order.
        _take(above, limit - len(chosen))
        _take(viral, limit - len(chosen))
        _take(unscored, limit - len(chosen))

    # Present in descending performance order for intuitive contact-sheet scanning.
    chosen.sort(
        key=lambda it: (
            _TIER_ORDER.get(str(it.get("performance_tier") or "unscored"), 4),
            -(_safe_float(it.get("outlier_score")) or -1.0),
            str(it["video_id"]),
        )
    )
    return chosen


def _resolve_first_frame_path(item: dict[str, Any], out_dir: Path) -> Path | None:
    explicit = str(item.get("first_frame_path") or "").strip()
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        rel = out_dir / explicit
        if rel.is_file():
            return rel

    run_dir_raw = str(item.get("local_run_dir") or "").strip()
    if not run_dir_raw:
        return None
    run_dir = Path(run_dir_raw)
    if not run_dir.is_dir():
        alt = out_dir / run_dir_raw
        if alt.is_dir():
            run_dir = alt
        else:
            return None

    direct = run_dir / "rea" / "shots" / "shot_001_first.jpg"
    if direct.is_file():
        return direct
    shots_dir = run_dir / "rea" / "shots"
    if shots_dir.is_dir():
        for cand_name in ("shot_001_first.png", "shot_001_first.webp", "shot_001_mid.jpg"):
            cand = shots_dir / cand_name
            if cand.is_file():
                return cand
    return None


def _cluster_cover_shared_palette(
    items: list[dict[str, Any]],
    *,
    rgb_tol: float = 28.0,
) -> list[dict[str, Any]]:
    eligible = [it for it in items if isinstance(it.get("dominant_palette"), list) and it["dominant_palette"]]
    if not eligible:
        return []

    clusters: list[dict[str, Any]] = []
    for it in eligible:
        vid = str(it.get("video_id") or "")
        for entry in it["dominant_palette"]:
            hx = str((entry or {}).get("hex") or "").strip().lower()
            if len(hx) != 7 or not hx.startswith("#"):
                continue
            rgb = _hex_to_rgb(hx)
            matched: dict[str, Any] | None = None
            for cl in clusters:
                cr, cg, cb = cl["rgb"]
                dist = math.sqrt((rgb[0] - cr) ** 2 + (rgb[1] - cg) ** 2 + (rgb[2] - cb) ** 2)
                if dist <= rgb_tol:
                    matched = cl
                    break
            if matched is None:
                clusters.append({"hex": hx, "rgb": rgb, "video_refs": [vid], "variants": [hx]})
            else:
                if vid not in matched["video_refs"]:
                    matched["video_refs"].append(vid)
                if hx not in matched["variants"]:
                    matched["variants"].append(hx)

    out = [
        {
            "hex": cl["hex"],
            "variants": cl["variants"][:4],
            "cover_count": len(cl["video_refs"]),
            "eligible_n": len(eligible),
            "support_rate": round(len(cl["video_refs"]) / len(eligible), 3),
            "video_refs": cl["video_refs"],
        }
        for cl in clusters
    ]
    out.sort(key=lambda c: (-int(c["cover_count"]), str(c["hex"])))
    return out[:8]


def _compare_numeric_cover_metric(
    all_items: list[dict[str, Any]],
    viral_items: list[dict[str, Any]],
    baseline_items: list[dict[str, Any]],
    key: str,
    *,
    ndigits: int = 3,
) -> dict[str, Any]:
    all_vals = [float(it[key]) for it in all_items if _safe_float(it.get(key)) is not None]
    v_vals = [float(it[key]) for it in viral_items if _safe_float(it.get(key)) is not None]
    b_vals = [float(it[key]) for it in baseline_items if _safe_float(it.get(key)) is not None]
    v_med = _median_or_none(v_vals, ndigits=ndigits)
    b_med = _median_or_none(b_vals, ndigits=ndigits)
    return {
        "eligible_n": len(all_vals),
        "all_median": _median_or_none(all_vals, ndigits=ndigits),
        "all_mean": _mean_or_none(all_vals, ndigits=ndigits),
        "viral_n": len(v_vals),
        "viral_median": v_med,
        "baseline_n": len(b_vals),
        "baseline_median": b_med,
        "delta": round(v_med - b_med, ndigits) if (v_med is not None and b_med is not None) else None,
    }


def _make_cover_pattern(
    *,
    pattern_id: str,
    title: str,
    rule: str,
    support_n: int,
    eligible_n: int,
    video_refs: list[str],
    counterexamples: list[dict[str, str]],
) -> dict[str, Any]:
    rate = round(support_n / eligible_n, 3) if eligible_n > 0 else 0.0
    return {
        "pattern_id": pattern_id,
        "dimension": "cover",
        "title": title,
        "rule": rule,
        "support_n": int(support_n),
        "eligible_n": int(eligible_n),
        "support_rate": rate,
        "video_refs": list(video_refs),
        "counterexamples": list(counterexamples),
        "source": "tool_measured",
    }


def _extract_cover_dna_patterns(
    items: list[dict[str, Any]],
    summary: dict[str, Any],
    cohort_comparison: dict[str, Any],
) -> list[dict[str, Any]]:
    if not items:
        return []

    patterns: list[dict[str, Any]] = []
    n = len(items)

    # 1. Dominant cover orientation
    ori_counts: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        ori_counts.setdefault(str(it.get("orientation") or "square_1_1"), []).append(it)
    top_ori, top_ori_items = max(ori_counts.items(), key=lambda kv: (len(kv[1]), kv[0]))
    ori_refs = [str(it["video_id"]) for it in top_ori_items]
    ori_ref_set = set(ori_refs)
    ori_ce = [
        {
            "video_id": str(it["video_id"]),
            "title": str(it.get("title") or it["video_id"]),
            "why_exception": (
                f"封面画幅为「{_ORIENTATION_ZH.get(str(it['orientation']), str(it['orientation']))}」"
                f"（{it['width']}×{it['height']}），非主流「{_ORIENTATION_ZH.get(top_ori, top_ori)}」"
            ),
        }
        for it in items
        if str(it["video_id"]) not in ori_ref_set
    ]
    patterns.append(
        _make_cover_pattern(
            pattern_id="dna_cover_orientation",
            title=f"主流封面画幅：{_ORIENTATION_ZH.get(top_ori, top_ori)}",
            rule=(
                f"已取证 {n} 张封面中，{len(top_ori_items)}/{n}（{len(top_ori_items) / n:.0%}）"
                f"采用「{_ORIENTATION_ZH.get(top_ori, top_ori)}」画幅规格。"
            ),
            support_n=len(top_ori_items),
            eligible_n=n,
            video_refs=ori_refs,
            counterexamples=ori_ce[:8],
        )
    )

    # 2. Dominant background theme (dark_bg / mid_tone / light_bg)
    theme_counts: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        theme_counts.setdefault(str(it.get("theme") or "mid_tone"), []).append(it)
    top_theme, top_theme_items = max(theme_counts.items(), key=lambda kv: (len(kv[1]), kv[0]))
    theme_refs = [str(it["video_id"]) for it in top_theme_items]
    theme_ref_set = set(theme_refs)
    theme_ce = [
        {
            "video_id": str(it["video_id"]),
            "title": str(it.get("title") or it["video_id"]),
            "why_exception": (
                f"底色主题为「{_THEME_ZH.get(str(it['theme']), str(it['theme']))}」"
                f"（平均亮度 {float(it['luma_mean']):.1f}），偏离主流「{_THEME_ZH.get(top_theme, top_theme)}」"
            ),
        }
        for it in items
        if str(it["video_id"]) not in theme_ref_set
    ]
    dark_cmp = cohort_comparison.get("dark_bg_ratio") or {}
    dark_note = ""
    if dark_cmp.get("viral_ratio") is not None and dark_cmp.get("baseline_ratio") is not None:
        dark_note = (
            f"；其中爆款组暗底占比 {float(dark_cmp['viral_ratio']):.0%} "
            f"vs 基线组 {float(dark_cmp['baseline_ratio']):.0%}"
        )
    patterns.append(
        _make_cover_pattern(
            pattern_id="dna_cover_theme",
            title=f"核心封面底色：{_THEME_ZH.get(top_theme, top_theme)}",
            rule=(
                f"已取证 {n} 张封面中，{len(top_theme_items)}/{n}（{len(top_theme_items) / n:.0%}）"
                f"属于「{_THEME_ZH.get(top_theme, top_theme)}」明度体系{dark_note}。"
            ),
            support_n=len(top_theme_items),
            eligible_n=n,
            video_refs=theme_refs,
            counterexamples=theme_ce[:8],
        )
    )

    # 3. Contrast & high-pop visual punch
    high_contrast_items = [it for it in items if float(it.get("luma_contrast") or 0.0) >= 110.0]
    high_contrast_dominant = len(high_contrast_items) >= max(1, (n + 1) // 2)
    if high_contrast_dominant:
        sup_c = high_contrast_items
        ce_c = [it for it in items if float(it.get("luma_contrast") or 0.0) < 110.0]
        c_title = "高对比度封面视觉冲击（P90-P10 ≥ 110）"
        c_rule_tail = "维持 ≥110 的高明暗对比度"
    else:
        sup_c = [it for it in items if float(it.get("luma_contrast") or 0.0) < 110.0]
        ce_c = high_contrast_items
        c_title = "柔和低反差封面基调（P90-P10 < 110）"
        c_rule_tail = "亮度对比度 <110，偏柔和统一影调"

    def _contrast_ce_reason(it: dict[str, Any]) -> str:
        val = float(it["luma_contrast"])
        if high_contrast_dominant:
            return f"亮度对比度仅 {val:.1f}（<110），画面偏柔和低反差"
        return f"亮度对比度达 {val:.1f}（≥110），明显高于账号常规反差"

    med_contrast = summary.get("median_contrast")
    med_pop = summary.get("median_accent_pop")
    patterns.append(
        _make_cover_pattern(
            pattern_id="dna_cover_contrast",
            title=c_title,
            rule=(
                f"已取证 {n} 张封面中，{len(sup_c)}/{n}（{len(sup_c) / n:.0%}）{c_rule_tail}"
                f"（全样本中位对比度 {med_contrast if med_contrast is not None else '-'}，"
                f"中位高亮撞色占比 {float(med_pop) * 100:.1f}%）。"
                if med_pop is not None
                else f"已取证 {n} 张封面中，{len(sup_c)}/{n}（{len(sup_c) / n:.0%}）{c_rule_tail}。"
            ),
            support_n=len(sup_c),
            eligible_n=n,
            video_refs=[str(it["video_id"]) for it in sup_c],
            counterexamples=[
                {
                    "video_id": str(it["video_id"]),
                    "title": str(it.get("title") or it["video_id"]),
                    "why_exception": _contrast_ce_reason(it),
                }
                for it in ce_c[:8]
            ],
        )
    )

    # 4. Shared cover palette anchor
    shared_palette = summary.get("shared_palette") or []
    if shared_palette:
        anchor = shared_palette[0]
        eligible_pal = [it for it in items if it.get("dominant_palette")]
        ref_set = set(anchor["video_refs"])
        ce_pal = [
            {
                "video_id": str(it["video_id"]),
                "title": str(it.get("title") or it["video_id"]),
                "why_exception": (
                    "封面主色板为 "
                    + ", ".join(str(p["hex"]) for p in (it.get("dominant_palette") or [])[:3])
                    + f"，未命中共享色锚 {anchor['hex']}"
                ),
            }
            for it in eligible_pal
            if str(it["video_id"]) not in ref_set
        ]
        top3 = " / ".join(str(c["hex"]) for c in shared_palette[:3])
        patterns.append(
            _make_cover_pattern(
                pattern_id="dna_cover_palette_anchor",
                title=f"封面跨片共享色锚：{anchor['hex']}",
                rule=(
                    f"{anchor['cover_count']}/{anchor['eligible_n']} 张封面共享色相锚点 `{anchor['hex']}`"
                    f"（RGB 距离 ≤28 聚类），账号封面高频主色：{top3}。"
                ),
                support_n=int(anchor["cover_count"]),
                eligible_n=int(anchor["eligible_n"]),
                video_refs=list(anchor["video_refs"]),
                counterexamples=ce_pal[:8],
            )
        )

    # 5. Focal layout zone
    zone_counts: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        zone_counts.setdefault(str(it.get("focal_zone") or "center"), []).append(it)
    top_zone, top_zone_items = max(zone_counts.items(), key=lambda kv: (len(kv[1]), kv[0]))
    zone_refs = [str(it["video_id"]) for it in top_zone_items]
    zone_ref_set = set(zone_refs)
    zone_ce = [
        {
            "video_id": str(it["video_id"]),
            "title": str(it.get("title") or it["video_id"]),
            "why_exception": (
                f"视觉梯度重心位于「{_FOCAL_ZONE_ZH.get(str(it['focal_zone']), str(it['focal_zone']))}」"
                f"（y={float((it.get('focal_point') or {}).get('y', 0.5)):.2f}）"
            ),
        }
        for it in items
        if str(it["video_id"]) not in zone_ref_set
    ]
    patterns.append(
        _make_cover_pattern(
            pattern_id="dna_cover_focal_zone",
            title=f"封面视觉重心区：{_FOCAL_ZONE_ZH.get(top_zone, top_zone)}",
            rule=(
                f"已取证 {n} 张封面中，{len(top_zone_items)}/{n}（{len(top_zone_items) / n:.0%}）"
                f"的边缘梯度重心落在「{_FOCAL_ZONE_ZH.get(top_zone, top_zone)}」。"
            ),
            support_n=len(top_zone_items),
            eligible_n=n,
            video_refs=zone_refs,
            counterexamples=zone_ce[:8],
        )
    )

    # 6. Custom cover vs first-frame similarity (only when evaluated on real covers)
    tested_ff = [it for it in items if it.get("cover_vs_first_frame_sim") is not None]
    if tested_ff:
        custom_yes = [it for it in tested_ff if it.get("is_custom_cover_likely") is True]
        custom_no = [it for it in tested_ff if it.get("is_custom_cover_likely") is False]
        custom_dominant = len(custom_yes) >= len(custom_no)
        if custom_dominant:
            sup_ff, ce_ff = custom_yes, custom_no
            ff_title = "倾向独立精修/定制封面〔工具测量 · 相似度推断〕"
            ff_desc = (
                f"封面与首帧 32×32 归一化 RGB 余弦相似度 < {_CUSTOM_COVER_SIM_THRESHOLD:.2f}"
                "（随机基线≈0.00），疑似独立定制封面"
            )
        else:
            sup_ff, ce_ff = custom_no, custom_yes
            ff_title = "倾向直接截取视频首帧作封面〔工具测量 · 相似度推断〕"
            ff_desc = (
                f"封面与首帧 32×32 归一化 RGB 余弦相似度 ≥ {_CUSTOM_COVER_SIM_THRESHOLD:.2f}"
                "（随机基线≈0.00），与开场首帧高度一致"
            )

        def _ff_ce_reason(it: dict[str, Any]) -> str:
            sim_val = float(it["cover_vs_first_frame_sim"])
            if custom_dominant:
                return f"与首帧相似度高达 {sim_val:.2f}，疑似直接截取首帧"
            return f"与首帧相似度仅 {sim_val:.2f}，疑似单独制作封面"

        patterns.append(
            _make_cover_pattern(
                pattern_id="dna_cover_custom_vs_first_frame",
                title=ff_title,
                rule=(
                    f"存在首帧对照的 {len(tested_ff)} 条视频中，{len(sup_ff)}/{len(tested_ff)}"
                    f"（{len(sup_ff) / len(tested_ff):.0%}）{ff_desc}。"
                ),
                support_n=len(sup_ff),
                eligible_n=len(tested_ff),
                video_refs=[str(it["video_id"]) for it in sup_ff],
                counterexamples=[
                    {
                        "video_id": str(it["video_id"]),
                        "title": str(it.get("title") or it["video_id"]),
                        "why_exception": _ff_ce_reason(it),
                    }
                    for it in ce_ff[:8]
                ],
            )
        )

    patterns.sort(
        key=lambda p: (
            -(float(p["support_rate"]) * min(1.0, int(p["eligible_n"]) / 3.0)),
            -int(p["support_n"]),
            str(p["pattern_id"]),
        )
    )
    return patterns


def _truncate_px(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: float,
) -> str:
    clean = " ".join(str(text or "").split())
    if not clean:
        return ""
    if draw.textlength(clean, font=font) <= max_w:
        return clean
    lo, hi = 1, len(clean)
    best = clean[:1]
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = clean[:mid].rstrip() + "…"
        if draw.textlength(cand, font=font) <= max_w:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _render_cover_wall_sheet(
    items: list[dict[str, Any]],
    out_path: Path,
    *,
    account_nickname: str = "",
    summary: dict[str, Any],
    font_path: Path | None = None,
) -> Path | None:
    """Render an 1800px-wide dark editorial contact sheet (4 cols × up to 6 rows)."""
    display_items = items[:24]
    if not display_items:
        return None

    resolved_font = font_path if (font_path is not None and font_path.is_file()) else resolve_chinese_font()
    font_h1 = load_font(resolved_font, 26)
    font_sub = load_font(resolved_font, 14)
    font_card_title = load_font(resolved_font, 15)
    font_meta = load_font(resolved_font, 13)
    font_badge = load_font(resolved_font, 12)

    canvas_w = 1800
    cols = 4
    margin_x = 30
    gap = 20
    # 30 + 4*420 + 3*20 + 30 == 1800 exactly
    card_w = (canvas_w - 2 * margin_x - (cols - 1) * gap) // cols
    inner_pad = 10
    thumb_w = card_w - 2 * inner_pad

    ori_counts = summary.get("orientation_counts") or {}
    v_cnt = int(ori_counts.get("vertical_9_16", 0))
    l_cnt = int(ori_counts.get("landscape_16_9", 0))
    if v_cnt > l_cnt and v_cnt >= len(display_items) / 2.0:
        thumb_h = 340
    elif l_cnt >= v_cnt and l_cnt >= len(display_items) / 2.0:
        thumb_h = 225
    else:
        thumb_h = 270

    meta_h = 94
    card_h = inner_pad + thumb_h + meta_h
    header_h = 114
    footer_h = 28
    rows = (len(display_items) + cols - 1) // cols
    canvas_h = header_h + gap + rows * (card_h + gap) + footer_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), "#0b1120")
    draw = ImageDraw.Draw(canvas)

    # Editorial Header
    draw.rectangle([0, 0, canvas_w, header_h], fill="#0f172a")
    draw.line([(0, header_h), (canvas_w, header_h)], fill="#1e293b", width=2)

    nick_txt = f" · {account_nickname}" if account_nickname else ""
    draw.text(
        (margin_x, 18),
        f"作品封面视觉取证联系表{nick_txt}  〔工具测量〕",
        fill="#f8fafc",
        font=font_h1,
    )

    dark_pct = round(float(summary.get("dark_bg_ratio") or 0.0) * 100.0, 1)
    med_c = summary.get("median_contrast")
    med_s = summary.get("median_saturation")
    med_p = summary.get("median_accent_pop")
    sub_line = (
        f"展示 {len(display_items)} 张封面 | 暗底占比 {dark_pct:.1f}% | "
        f"中位对比度 {f'{med_c:.1f}' if med_c is not None else '-'} | "
        f"中位饱和度 {f'{float(med_s) * 100:.1f}%' if med_s is not None else '-'} | "
        f"中位撞色占比 {f'{float(med_p) * 100:.1f}%' if med_p is not None else '-'}"
    )
    draw.text((margin_x, 56), sub_line, fill="#94a3b8", font=font_sub)

    # Header Legend Pills
    lx = margin_x
    ly = 82
    legend_entries = [
        ("爆款 ≥2.0x", "#e11d48", "#ffffff"),
        ("高于中位", "#7c3aed", "#ffffff"),
        ("基线", "#0284c7", "#ffffff"),
        ("低于基线", "#475569", "#f8fafc"),
        ("暗底", "#1e293b", "#f8fafc"),
        ("亮底", "#f1f5f9", "#0f172a"),
    ]
    for label, fill_c, txt_c in legend_entries:
        bb = draw.textbbox((0, 0), label, font=font_badge)
        pw = round(bb[2] - bb[0]) + 14
        ph = round(bb[3] - bb[1]) + 8
        draw.rounded_rectangle([lx, ly, lx + pw, ly + ph], radius=5, fill=fill_c)
        draw.text((lx + 7, ly + 3), label, fill=txt_c, font=font_badge)
        lx += pw + 10
    draw.text(
        (lx + 6, ly + 3),
        "提示：本图仅展示像素级工具测量，真人/标题文案/CTR 机制需由 Agent 看图复核填写",
        fill="#64748b",
        font=font_badge,
    )

    for idx, it in enumerate(display_items):
        r, c = divmod(idx, cols)
        x0 = margin_x + c * (card_w + gap)
        y0 = header_h + gap + r * (card_h + gap)
        tier = str(it.get("performance_tier") or "unscored")
        is_viral = tier == "viral_outlier"

        border_col = "#e11d48" if is_viral else "#334155"
        draw.rounded_rectangle(
            [x0, y0, x0 + card_w, y0 + card_h],
            radius=10,
            fill="#151f32",
            outline=border_col,
            width=2 if is_viral else 1,
        )

        # Letterboxed thumbnail stage
        tx = x0 + inner_pad
        ty = y0 + inner_pad
        draw.rectangle([tx, ty, tx + thumb_w, ty + thumb_h], fill="#090d16", outline="#1e293b")

        img_path = Path(str(it.get("local_path") or ""))
        if img_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                src_im = _open_rgb_image(img_path)
                ow, oh = src_im.size
                scale = min(thumb_w / max(1, ow), thumb_h / max(1, oh))
                nw = max(1, min(thumb_w, round(ow * scale)))
                nh = max(1, min(thumb_h, round(oh * scale)))
                resized = src_im.resize((nw, nh), Image.Resampling.LANCZOS)
                ox = tx + (thumb_w - nw) // 2
                oy = ty + (thumb_h - nh) // 2
                canvas.paste(resized, (ox, oy))

        # Top-left performance badge
        tier_zh, tier_fill, tier_txt = _TIER_BADGE.get(tier, _TIER_BADGE["unscored"])
        score = _safe_float(it.get("outlier_score"))
        perf_label = f"{score:.2f}x {tier_zh}" if score is not None else tier_zh
        p_bb = draw.textbbox((0, 0), perf_label, font=font_badge)
        p_w = round(p_bb[2] - p_bb[0]) + 16
        p_h = round(p_bb[3] - p_bb[1]) + 8
        draw.rounded_rectangle([tx + 8, ty + 8, tx + 8 + p_w, ty + 8 + p_h], radius=6, fill=tier_fill)
        draw.text((tx + 16, ty + 11), perf_label, fill=tier_txt, font=font_badge)

        # Top-right theme badge
        theme = str(it.get("theme") or "mid_tone")
        theme_label = _THEME_ZH.get(theme, theme)
        if theme == "light_bg":
            t_fill, t_txt, t_outline = "#f1f5f9", "#0f172a", "#cbd5e1"
        elif theme == "dark_bg":
            t_fill, t_txt, t_outline = "#0f172a", "#f8fafc", "#64748b"
        else:
            t_fill, t_txt, t_outline = "#475569", "#f8fafc", "#64748b"
        t_bb = draw.textbbox((0, 0), theme_label, font=font_badge)
        t_w = round(t_bb[2] - t_bb[0]) + 14
        t_h = round(t_bb[3] - t_bb[1]) + 8
        t_x0 = tx + thumb_w - 8 - t_w
        draw.rounded_rectangle(
            [t_x0, ty + 8, t_x0 + t_w, ty + 8 + t_h],
            radius=6,
            fill=t_fill,
            outline=t_outline,
            width=1,
        )
        draw.text((t_x0 + 7, ty + 11), theme_label, fill=t_txt, font=font_badge)

        # Optional fallback tag at bottom-left of thumbnail
        if it.get("cover_source") == "first_frame_fallback":
            fb_lbl = "首帧回退"
            f_bb = draw.textbbox((0, 0), fb_lbl, font=font_badge)
            f_w = round(f_bb[2] - f_bb[0]) + 12
            f_h = round(f_bb[3] - f_bb[1]) + 6
            draw.rounded_rectangle(
                [tx + 8, ty + thumb_h - 8 - f_h, tx + 8 + f_w, ty + thumb_h - 8],
                radius=5,
                fill="#b45309",
            )
            draw.text((tx + 14, ty + thumb_h - 8 - f_h + 2), fb_lbl, fill="#ffffff", font=font_badge)

        # Bottom caption: Title + micro-metrics + dominant palette swatches
        cy = ty + thumb_h + 10
        raw_title = str(it.get("title") or it.get("video_id") or f"#{idx + 1}")
        title_str = _truncate_px(draw, f"#{idx + 1} {raw_title}", font_card_title, thumb_w - 4)
        draw.text((tx + 2, cy), title_str, fill="#f8fafc", font=font_card_title)

        contrast_v = float(it.get("luma_contrast") or 0.0)
        sat_pct = float(it.get("saturation_mean") or 0.0) * 100.0
        pop_pct = float(it.get("accent_pop_ratio") or 0.0) * 100.0
        clutter_v = float(it.get("visual_clutter") or 0.0)
        metrics_line = (
            f"对比度 {contrast_v:.0f} | 饱和度 {sat_pct:.0f}% | "
            f"撞色 {pop_pct:.1f}% | 复杂度 {clutter_v:.0f}"
        )
        draw.text(
            (tx + 2, cy + 26),
            _truncate_px(draw, metrics_line, font_meta, thumb_w - 4),
            fill="#94a3b8",
            font=font_meta,
        )

        # Palette chips + focal zone + orientation
        sx = tx + 2
        sy = cy + 54
        for swatch in (it.get("dominant_palette") or [])[:4]:
            hx = str((swatch or {}).get("hex") or "#334155")
            if len(hx) == 7 and hx.startswith("#"):
                draw.rounded_rectangle(
                    [sx, sy, sx + 16, sy + 16],
                    radius=3,
                    fill=hx,
                    outline="#475569",
                    width=1,
                )
                sx += 20
        zone_txt = _FOCAL_ZONE_ZH.get(str(it.get("focal_zone") or "center"), "居中区")
        ori_txt = _ORIENTATION_ZH.get(str(it.get("orientation") or "square_1_1"), "方图")
        tail_txt = f"重心:{zone_txt} · {ori_txt}"
        draw.text(
            (sx + 6, sy + 1),
            _truncate_px(draw, tail_txt, font_badge, max(40, tx + thumb_w - sx - 8)),
            fill="#64748b",
            font=font_badge,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92, optimize=True)
    return out_path


def analyze_account_covers(
    catalog: dict[str, Any],
    *,
    out_dir: Path,
    max_covers: int = 24,
    download: bool = True,
    font_path: Path | None = None,
) -> dict[str, Any]:
    """Select, resolve/download, analyze, and synthesize Cover DNA + Contact Sheet for an account."""
    out_root = Path(out_dir)
    covers_dir = out_root / "agent" / "covers"
    warnings: list[str] = []

    raw_items = [it for it in (catalog.get("items") or []) if isinstance(it, dict)]
    selected = _select_prioritized_items(raw_items, max_covers=max_covers)

    analyzed_items: list[dict[str, Any]] = []
    downloaded_count = 0
    fallback_count = 0
    failed_count = 0

    for item in selected:
        vid = str(item.get("video_id") or "")
        title = str(item.get("title") or vid)
        cover_url = str(item.get("cover_url") or "").strip()
        outlier_score = _safe_float(item.get("outlier_score"))
        tier = str(item.get("performance_tier") or "unscored")
        first_frame_path = _resolve_first_frame_path(item, out_root)

        resolved_path: Path | None = None
        cover_source = ""

        # 1. Explicit local cover file
        local_cover_raw = str(item.get("local_cover_path") or "").strip()
        if local_cover_raw:
            cand = Path(local_cover_raw)
            if not cand.is_file():
                cand = out_root / local_cover_raw
            if cand.is_file():
                resolved_path = cand
                cover_source = "local_cover"

        # 2. Cached downloaded cover file
        cache_name = safe_cover_filename(vid or cover_url)
        cache_path = covers_dir / cache_name
        if resolved_path is None and cache_path.is_file():
            resolved_path = cache_path
            cover_source = "downloaded_cached"

        # 3. Online download when allowed
        if resolved_path is None and download and cover_url:
            dl_path = download_cover_image(cover_url, cache_path)
            if dl_path is not None and dl_path.is_file():
                resolved_path = dl_path
                cover_source = "downloaded"
                downloaded_count += 1
            else:
                warnings.append(f"[{vid}] 封面下载失败或图片无效：{cover_url[:80]}")

        # 4. Fallback to first frame of local run
        if resolved_path is None and first_frame_path is not None and first_frame_path.is_file():
            resolved_path = first_frame_path
            cover_source = "first_frame_fallback"
            fallback_count += 1

        if resolved_path is None:
            failed_count += 1
            if not cover_url and not local_cover_raw:
                warnings.append(f"[{vid}] 无可用 cover_url 或本地封面，已跳过。")
            elif not download and cover_url:
                warnings.append(f"[{vid}] 离线模式 (download=False) 且无本地封面/首帧回退，已跳过。")
            continue

        # Only compare cover vs first frame when cover itself is NOT the first-frame fallback.
        compare_ff = first_frame_path if cover_source != "first_frame_fallback" else None
        try:
            rec = analyze_cover_image(
                resolved_path,
                first_frame_path=compare_ff,
                video_id=vid,
                title=title,
                cover_url=cover_url,
                outlier_score=outlier_score,
                performance_tier=tier,
            )
            rec["cover_source"] = cover_source
            rec["relative_path"] = relative_posix(resolved_path, out_root)
            analyzed_items.append(rec)
        except (OSError, ValueError) as exc:
            failed_count += 1
            warnings.append(f"[{vid}] 封面解析失败 ({resolved_path.name}): {exc}")

    # Overall summary distributions
    orientation_counts: dict[str, int] = {
        "vertical_9_16": 0,
        "landscape_16_9": 0,
        "square_1_1": 0,
    }
    theme_counts: dict[str, int] = {
        "dark_bg": 0,
        "mid_tone": 0,
        "light_bg": 0,
    }
    focal_zone_counts: dict[str, int] = {
        "upper_third": 0,
        "center": 0,
        "lower_third": 0,
    }
    for it in analyzed_items:
        ori = str(it.get("orientation") or "square_1_1")
        orientation_counts[ori] = orientation_counts.get(ori, 0) + 1
        th = str(it.get("theme") or "mid_tone")
        theme_counts[th] = theme_counts.get(th, 0) + 1
        fz = str(it.get("focal_zone") or "center")
        focal_zone_counts[fz] = focal_zone_counts.get(fz, 0) + 1

    n_analyzed = len(analyzed_items)
    tested_ff = [it for it in analyzed_items if it.get("cover_vs_first_frame_sim") is not None]
    custom_yes = [it for it in tested_ff if it.get("is_custom_cover_likely") is True]

    summary: dict[str, Any] = {
        "orientation_counts": orientation_counts,
        "theme_counts": theme_counts,
        "focal_zone_counts": focal_zone_counts,
        "dark_bg_ratio": round(theme_counts["dark_bg"] / n_analyzed, 3) if n_analyzed else 0.0,
        "light_bg_ratio": round(theme_counts["light_bg"] / n_analyzed, 3) if n_analyzed else 0.0,
        "median_luma": _median_or_none([float(it["luma_mean"]) for it in analyzed_items], ndigits=2),
        "median_contrast": _median_or_none([float(it["luma_contrast"]) for it in analyzed_items], ndigits=2),
        "median_saturation": _median_or_none(
            [float(it["saturation_mean"]) for it in analyzed_items], ndigits=3
        ),
        "median_accent_pop": _median_or_none(
            [float(it["accent_pop_ratio"]) for it in analyzed_items], ndigits=4
        ),
        "median_clutter": _median_or_none([float(it["visual_clutter"]) for it in analyzed_items], ndigits=2),
        "shared_palette": _cluster_cover_shared_palette(analyzed_items),
        "custom_cover_tested_n": len(tested_ff),
        "custom_cover_likely_n": len(custom_yes),
        "custom_cover_likely_ratio": (
            round(len(custom_yes) / len(tested_ff), 3) if tested_ff else None
        ),
    }

    # Viral/High vs Baseline cohort comparison
    scored_items = [it for it in analyzed_items if _safe_float(it.get("outlier_score")) is not None]
    viral_items = [
        it
        for it in scored_items
        if it.get("performance_tier") == "viral_outlier" or float(it["outlier_score"]) >= 2.0
    ]
    baseline_items = [it for it in scored_items if it.get("performance_tier") == "baseline"]
    if viral_items and not baseline_items:
        baseline_items = [it for it in scored_items if it not in viral_items]

    if viral_items and baseline_items:
        cohort_split_mode = "viral_outlier_vs_baseline"
    elif len(scored_items) >= 2:
        ranked = sorted(scored_items, key=lambda it: float(it["outlier_score"]), reverse=True)
        mid = len(ranked) // 2
        viral_items = ranked[:mid]
        baseline_items = ranked[mid:]
        cohort_split_mode = "top_half_vs_bottom_half"
    else:
        viral_items = []
        baseline_items = []
        cohort_split_mode = "unscored_all_covers"

    all_dark_ratio = round(theme_counts["dark_bg"] / n_analyzed, 3) if n_analyzed else None
    v_dark_ratio = (
        round(sum(1 for it in viral_items if it.get("theme") == "dark_bg") / len(viral_items), 3)
        if viral_items
        else None
    )
    b_dark_ratio = (
        round(sum(1 for it in baseline_items if it.get("theme") == "dark_bg") / len(baseline_items), 3)
        if baseline_items
        else None
    )

    cohort_comparison: dict[str, Any] = {
        "cohort_split_mode": cohort_split_mode,
        "viral_n": len(viral_items),
        "baseline_n": len(baseline_items),
        "viral_video_ids": [str(it["video_id"]) for it in viral_items],
        "baseline_video_ids": [str(it["video_id"]) for it in baseline_items],
        "luma_mean": _compare_numeric_cover_metric(
            analyzed_items, viral_items, baseline_items, "luma_mean", ndigits=2
        ),
        "luma_contrast": _compare_numeric_cover_metric(
            analyzed_items, viral_items, baseline_items, "luma_contrast", ndigits=2
        ),
        "saturation_mean": _compare_numeric_cover_metric(
            analyzed_items, viral_items, baseline_items, "saturation_mean", ndigits=3
        ),
        "accent_pop_ratio": _compare_numeric_cover_metric(
            analyzed_items, viral_items, baseline_items, "accent_pop_ratio", ndigits=4
        ),
        "visual_clutter": _compare_numeric_cover_metric(
            analyzed_items, viral_items, baseline_items, "visual_clutter", ndigits=2
        ),
        "dark_bg_ratio": {
            "eligible_n": n_analyzed,
            "all_ratio": all_dark_ratio,
            "viral_n": len(viral_items),
            "viral_ratio": v_dark_ratio,
            "baseline_n": len(baseline_items),
            "baseline_ratio": b_dark_ratio,
            "delta": (
                round(v_dark_ratio - b_dark_ratio, 3)
                if (v_dark_ratio is not None and b_dark_ratio is not None)
                else None
            ),
        },
    }

    dna_patterns = _extract_cover_dna_patterns(analyzed_items, summary, cohort_comparison)

    account_info = catalog.get("account") if isinstance(catalog.get("account"), dict) else {}
    nickname = str((account_info or {}).get("nickname") or "").strip()

    wall_sheet_rel: str | None = None
    if analyzed_items:
        sheet_path = out_root / "agent" / "cover_wall_sheet.jpg"
        rendered = _render_cover_wall_sheet(
            analyzed_items,
            sheet_path,
            account_nickname=nickname,
            summary=summary,
            font_path=font_path,
        )
        if rendered is not None and rendered.is_file():
            wall_sheet_rel = relative_posix(rendered, out_root)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "source": "tool_measured",
        "eligible_count": len(selected),
        "analyzed_count": n_analyzed,
        "downloaded_count": downloaded_count,
        "fallback_count": fallback_count,
        "failed_count": failed_count,
        "cover_wall_sheet": wall_sheet_rel,
        "summary": summary,
        "cohort_comparison": cohort_comparison,
        "dna_patterns": dna_patterns,
        "items": analyzed_items,
        "warnings": warnings,
    }


def _fmt_metric_cell(val: float | None, *, is_pct: bool = False, ndigits: int = 1) -> str:
    if val is None:
        return "-"
    if is_pct:
        return f"{val * 100.0:.{ndigits}f}%"
    return f"{val:.{ndigits}f}"


def _fmt_delta_cell(val: float | None, *, is_pct: bool = False, ndigits: int = 1) -> str:
    if val is None:
        return "-"
    if is_pct:
        return f"{val * 100.0:+.{ndigits}f}pp"
    return f"{val:+.{ndigits}f}"


def render_account_cover_markdown(
    cover_manifest: dict[str, Any],
    *,
    account_nickname: str = "",
) -> str:
    """Render exhaustive Agent-facing `agent/04_cover_and_ctr_dna.md` separating tool vs Agent layers."""
    nick = str(account_nickname or "").strip()
    heading = f"# 作品封面与点击欲取证手册 · {nick}" if nick else "# 作品封面与点击欲取证手册"

    eligible_n = int(cover_manifest.get("eligible_count") or 0)
    analyzed_n = int(cover_manifest.get("analyzed_count") or 0)
    downloaded_n = int(cover_manifest.get("downloaded_count") or 0)
    fallback_n = int(cover_manifest.get("fallback_count") or 0)
    failed_n = int(cover_manifest.get("failed_count") or 0)
    wall_sheet = cover_manifest.get("cover_wall_sheet")
    summary = cover_manifest.get("summary") or {}
    cohort = cover_manifest.get("cohort_comparison") or {}
    patterns = cover_manifest.get("dna_patterns") or []
    items = cover_manifest.get("items") or []
    warnings = cover_manifest.get("warnings") or []

    lines: list[str] = [
        heading,
        "",
        (
            f"> 生成时间：`{cover_manifest.get('generated_at') or utc_now_iso()}` ｜ "
            f"Schema：`{cover_manifest.get('schema_version') or SCHEMA_VERSION}`"
        ),
        (
            "> **来源隔离声明**：本手册严格区分 **`〔工具测量〕`**（确定性像素统计、色板聚类、边缘梯度能量、32×32 RGB 相似度推断）"
            "与 **`〔Agent 看图判断〕`**（人物出镜/情绪、封面大字逐字抄录、构图公式、CTR 点击欲机制）。"
            "未经多模态看图复核，不得将工具测量直接推断为封面文案或人物表情结论。"
        ),
        "",
        "---",
        "",
        "## 一、封面库覆盖率与联系表索引〔工具测量〕",
        "",
        "| 覆盖维度 | 测量值 | 说明 |",
        "| --- | --- | --- |",
        f"| 纳入评估封面数 (`eligible_count`) | `{eligible_n}` | 优先覆盖爆款与高于中位样本，并保留基线/低于基线对照组 |",
        f"| 成功像素取证 (`analyzed_count`) | `{analyzed_n}` | 覆盖率 `{(analyzed_n / eligible_n * 100.0):.1f}%`"
        if eligible_n > 0
        else "| 成功像素取证 (`analyzed_count`) | `0` | 无可分析封面 |",
        (
            f"| 封面来源拆分 | 在线下载 `{downloaded_n}` / 首帧回退 `{fallback_n}` / 缺失失败 `{failed_n}` | "
            "首帧回退条目已在联系表与清单中显式标注 `first_frame_fallback` |"
        ),
        f"| 视觉联系表索引 | `{wall_sheet}` | 1800px 暗底网格联系表（最多 4×6=24 张），供 Agent 一次看全账号封面墙 |"
        if wall_sheet
        else "| 视觉联系表索引 | `未生成` | 当前无可用封面图像 |",
    ]

    ori_counts = summary.get("orientation_counts") or {}
    theme_counts = summary.get("theme_counts") or {}
    ori_desc = " / ".join(
        f"{_ORIENTATION_ZH.get(k, k)} `{int(ori_counts.get(k, 0))}`"
        for k in ("vertical_9_16", "landscape_16_9", "square_1_1")
    )
    theme_desc = " / ".join(
        f"{_THEME_ZH.get(k, k)} `{int(theme_counts.get(k, 0))}`"
        for k in ("dark_bg", "mid_tone", "light_bg")
    )
    shared_pal = summary.get("shared_palette") or []
    pal_desc = (
        "、".join(
            f"`{c['hex']}` ({c['cover_count']}/{c['eligible_n']})" for c in shared_pal[:5]
        )
        if shared_pal
        else "无共享色锚"
    )
    lines.extend(
        [
            f"| 画幅分布 | {ori_desc} | 按 `width / height` 确定性归类 |",
            f"| 底色主题分布 | {theme_desc} | 暗底 `<92` / 中调 `92–165` / 亮底 `>165`（0–255 亮度均值） |",
            f"| 跨片共享色板（RGB 距离 ≤28） | {pal_desc} | 便于下游复刻统一账号视觉识别色 |",
        ]
    )

    tested_ff = int(summary.get("custom_cover_tested_n") or 0)
    if tested_ff > 0:
        likely_n = int(summary.get("custom_cover_likely_n") or 0)
        likely_ratio = float(summary.get("custom_cover_likely_ratio") or 0.0)
        lines.append(
            f"| 疑似独立精修封面比例〔工具测量 · 相似度推断〕 | `{likely_n}/{tested_ff}` (`{likely_ratio:.0%}`) | "
            f"基于 32×32 归一化 RGB 余弦相似度 `< {_CUSTOM_COVER_SIM_THRESHOLD:.2f}`（随机基线≈0.00） |"
        )

    if warnings:
        lines.extend(["", "> **取证告警**："])
        for w in warnings[:10]:
            lines.append(f"> - {w}")

    # Section 2: Viral vs Baseline Cohort Comparison
    split_mode = str(cohort.get("cohort_split_mode") or "unscored_all_covers")
    v_n = int(cohort.get("viral_n") or 0)
    b_n = int(cohort.get("baseline_n") or 0)
    split_zh = {
        "viral_outlier_vs_baseline": "爆款组 (≥2.0x) vs 基线对照组",
        "top_half_vs_bottom_half": "高表现半区 vs 低表现半区（无严格 ≥2.0x 爆款，自动降级相对对比）",
        "unscored_all_covers": "无可用离群倍率指标（仅展示全样本中位基准）",
    }.get(split_mode, split_mode)

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、爆款组 vs 基线组封面视觉参数对照表〔工具测量〕",
            "",
            f"- 对照切分口径：`{split_mode}`（{split_zh}；高表现组 `n={v_n}` vs 对照组 `n={b_n}`）",
            "",
            f"| 封面视觉参数〔工具测量〕 | 全样本 (n={analyzed_n}) | 爆款/高表现组 (n={v_n}) | 基线对照组 (n={b_n}) | 差值 (爆款-基线) | 视觉含义 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    metric_specs: list[tuple[str, str, bool, int, str]] = [
        ("luma_mean", "平均亮度 (0–255)", False, 1, "越低越暗底科技/深色风，越高越亮白清爽风"),
        ("luma_contrast", "亮度对比度 (P90-P10)", False, 1, "明暗跨度越大，封面主体与文字越跳出信息流"),
        ("saturation_mean", "平均饱和度", True, 1, "整体色彩鲜艳程度（0–100%）"),
        ("accent_pop_ratio", "高亮撞色像素占比", True, 1, "高饱和高亮注意像素占比（S≥0.55 & V≥0.45）"),
        ("visual_clutter", "视觉复杂度 (0–100)", False, 1, "归一化边缘梯度能量（|dx|+|dy|），反映元素密集度"),
    ]
    for key, label, is_pct, nd, meaning in metric_specs:
        m = cohort.get(key) or {}
        lines.append(
            f"| {label} | {_fmt_metric_cell(_safe_float(m.get('all_median')), is_pct=is_pct, ndigits=nd)} | "
            f"{_fmt_metric_cell(_safe_float(m.get('viral_median')), is_pct=is_pct, ndigits=nd)} | "
            f"{_fmt_metric_cell(_safe_float(m.get('baseline_median')), is_pct=is_pct, ndigits=nd)} | "
            f"{_fmt_delta_cell(_safe_float(m.get('delta')), is_pct=is_pct, ndigits=nd)} | {meaning} |"
        )

    dark_m = cohort.get("dark_bg_ratio") or {}
    lines.append(
        f"| 暗底封面比例 (luma<92) | {_fmt_metric_cell(_safe_float(dark_m.get('all_ratio')), is_pct=True, ndigits=1)} | "
        f"{_fmt_metric_cell(_safe_float(dark_m.get('viral_ratio')), is_pct=True, ndigits=1)} | "
        f"{_fmt_metric_cell(_safe_float(dark_m.get('baseline_ratio')), is_pct=True, ndigits=1)} | "
        f"{_fmt_delta_cell(_safe_float(dark_m.get('delta')), is_pct=True, ndigits=1)} | 深色背景占比（常配高对比荧光大字） |"
    )

    if split_mode == "unscored_all_covers":
        lines.extend(
            [
                "",
                "> 注：当前封面样本缺少可比互动离群倍率，无法计算爆款组与基线组差值，仅提供全样本基线。",
            ]
        )
    elif v_n < 2 or b_n < 2:
        lines.extend(
            [
                "",
                f"> 小样本提示：当前分组样本量偏少（爆款组 n={v_n}，基线组 n={b_n}），差值仅供参考，建议结合看图复核判断。",
            ]
        )

    # Section 3: Cross-video Cover DNA Patterns & Counterexamples
    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、跨片封面 DNA 规律与反例表〔工具测量〕",
            "",
        ]
    )
    if patterns:
        lines.extend(
            [
                "| 规律 ID | 维度 | 核心结论〔工具测量〕 | 支持度 (`support_n / eligible_n`) | 反例数 | 反例摘要 |",
                "| --- | --- | --- | ---: | ---: | --- |",
            ]
        )
        for p in patterns:
            sup_n = int(p.get("support_n") or 0)
            elig_n = int(p.get("eligible_n") or 0)
            rate = float(p.get("support_rate") or 0.0)
            ces = p.get("counterexamples") or []
            ce_summary = (
                "；".join(
                    f"`{_md_escape(ce.get('video_id'))}`: {_md_escape(ce.get('why_exception'))}"
                    for ce in ces[:2]
                )
                if ces
                else "无反例（全样本一致）"
            )
            lines.append(
                f"| `{_md_escape(p.get('pattern_id'))}` | 封面 (`cover`) | "
                f"**{_md_escape(p.get('title'))}**：{_md_escape(p.get('rule'))} | "
                f"`{sup_n}/{elig_n}` (`{rate:.0%}`) | `{len(ces)}` | {ce_summary} |"
            )
    else:
        lines.append("_暂无可提炼的封面 DNA 规律（已取证封面数为 0）。_")

    # Section 4: Per-cover Exhaustive Forensics Table
    lines.extend(
        [
            "",
            "---",
            "",
            "## 四、逐条封面参数清单〔工具测量〕",
            "",
        ]
    )
    if items:
        lines.extend(
            [
                "| # | video_id | 离群倍率 | 标题 | 横竖屏 | 底色主题 | 主色板 Hex | 对比度 / 撞色% | 视觉重心区 (上/中带能量) | 封面来源 / 定制推断 | 本地路径 |",
                "| ---: | --- | ---: | --- | --- | --- | --- | ---: | --- | --- | --- |",
            ]
        )
        for idx, it in enumerate(items, start=1):
            vid = _md_escape(it.get("video_id") or "")
            sc = _safe_float(it.get("outlier_score"))
            tier = str(it.get("performance_tier") or "unscored")
            tier_zh = _TIER_BADGE.get(tier, _TIER_BADGE["unscored"])[0]
            sc_txt = f"{sc:.2f}x ({tier_zh})" if sc is not None else tier_zh
            ttl = _md_escape(it.get("title") or vid)
            if len(ttl) > 36:
                ttl = ttl[:35] + "…"
            ori = _ORIENTATION_ZH.get(str(it.get("orientation") or ""), str(it.get("orientation") or "-"))
            th = _THEME_ZH.get(str(it.get("theme") or ""), str(it.get("theme") or "-"))
            pal = " ".join(f"`{p['hex']}`" for p in (it.get("dominant_palette") or [])[:3]) or "-"
            con = float(it.get("luma_contrast") or 0.0)
            pop = float(it.get("accent_pop_ratio") or 0.0) * 100.0
            fz = _FOCAL_ZONE_ZH.get(str(it.get("focal_zone") or "center"), "居中区")
            u_en = float(it.get("upper_text_band_energy") or 0.0)
            c_en = float(it.get("center_text_band_energy") or 0.0)
            src_kind = str(it.get("cover_source") or "local_cover")
            sim_v = _safe_float(it.get("cover_vs_first_frame_sim"))
            if sim_v is not None:
                is_cust = "疑似定制" if it.get("is_custom_cover_likely") else "近首帧"
                src_col = f"{src_kind} / {is_cust} (sim={sim_v:.2f})"
            else:
                src_col = src_kind
            loc = _md_escape(it.get("relative_path") or it.get("local_path") or "-")
            lines.append(
                f"| {idx} | `{vid}` | {sc_txt} | {ttl} | {ori} | {th} | {pal} | "
                f"{con:.0f} / {pop:.1f}% | {fz} ({u_en:.0f}/{c_en:.0f}) | {src_col} | `{loc}` |"
            )
    else:
        lines.append("_暂无逐条封面取证记录。_")

    # Section 5: Agent Visual Review Slot (strictly separated)
    reviewed_items = [
        it for it in items if isinstance(it.get("agent_judgment"), dict) and it["agent_judgment"].get("reviewed")
    ]
    unreviewed_items = [it for it in items if it not in reviewed_items]

    lines.extend(
        [
            "",
            "---",
            "",
            "## 五、Agent 看图判断与点击欲复核〔Agent 看图判断待填/已填〕",
            "",
        ]
    )

    if reviewed_items:
        lines.extend(
            [
                f"### 已复核封面（`{len(reviewed_items)}/{len(items)}`）〔Agent 判断〕",
                "",
                "| video_id | 真人出镜 | 封面文字逐字稿 | 封面构图公式 | CTR 点击欲机制 | 视觉层级与复刻要点 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for it in reviewed_items:
            aj = it["agent_judgment"]
            face_val = aj.get("has_human_face")
            face_txt = "是" if face_val is True else ("否" if face_val is False else "未填")
            lines.append(
                f"| `{_md_escape(it.get('video_id'))}` | {face_txt} | "
                f"{_md_escape(aj.get('cover_text_verbatim') or '-')} | "
                f"{_md_escape(aj.get('cover_formula') or '-')} | "
                f"{_md_escape(aj.get('ctr_hook_mechanism') or '-')} | "
                f"{_md_escape(aj.get('visual_hierarchy_note') or '-')} |"
            )
        lines.append("")

    if unreviewed_items:
        sheet_ref = f"`{wall_sheet}`" if wall_sheet else "本地封面原图"
        lines.extend(
            [
                f"### 待多模态 Agent 看图复核（`{len(unreviewed_items)}/{len(items)}`）〔Agent 看图判断待填〕",
                "",
                f"请打开封面联系表 {sheet_ref}（或按上表本地路径逐张查看原图），重点对比爆款与基线封面并补齐以下 5 个判断字段：",
                "",
                "1. **`has_human_face`**：是否真人出镜 / 情绪特写 / 眼神指向，还是纯界面/产品/成果图？",
                "2. **`cover_text_verbatim`**：封面主大字、副标题、红黄角标文字逐字抄录（用于与视频标题对比是否「互补而非重复」）。",
                "3. **`cover_formula`**：提炼可复刻的封面模板（例：`暗底居中荧光黄大字 + 下半区成品前后对比图`）。",
                "4. **`ctr_hook_mechanism`**：核心点击欲抓手（好奇缺口 / 强利益结果 / 极端反差 / 痛点警告 / 权威背书）。",
                "5. **`visual_hierarchy_note`**：0.5 秒第一眼视觉落点 → 第二眼信息补充 → 复刻时的字体字号/留白/安全区建议。",
                "",
                "| 待复核 video_id | 离群倍率 | `has_human_face` | `cover_text_verbatim` | `cover_formula` | `ctr_hook_mechanism` | `visual_hierarchy_note` |",
                "| --- | ---: | --- | --- | --- | --- | --- |",
            ]
        )
        for it in unreviewed_items[:12]:
            sc = _safe_float(it.get("outlier_score"))
            sc_s = f"{sc:.2f}x" if sc is not None else "无指标"
            lines.append(
                f"| `{_md_escape(it.get('video_id'))}` | {sc_s} | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` |"
            )
        if len(unreviewed_items) > 12:
            lines.append(f"\n> 其余 {len(unreviewed_items) - 12} 张待复核封面见第四节清单。")
    elif not items:
        lines.append("_暂无可供 Agent 看图复核的封面样本。_")

    return "\n".join(lines).rstrip() + "\n"
