"""Frozen v2.0 canonical data contracts, scoped IDs, registries, and validation primitives.

All v2.0 engines (assets, text_motion_tracker, performance, structure, agent_blueprint,
human_atlas, account_scraper, account_engine) share these immutable conventions so
parallel modules integrate cleanly without schema drift.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "video-rea-studio.v2.0"

HUMAN_VIDEO_ALLOWLIST: frozenset[str] = frozenset({
    "atlas.html",
    "overview_atlas.png",
    "rhythm_atlas.png",
})

HUMAN_ACCOUNT_ALLOWLIST: frozenset[str] = frozenset({
    "account_atlas.html",
    "account_dna.png",
})

SOURCE_STATUS_VALUES: frozenset[str] = frozenset({
    "verified_metadata",
    "inferred_signal",
    "inferred_agent",
    "unknown",
})

RIGHTS_STATUS_VALUES: frozenset[str] = frozenset({
    "owned_original",
    "verified_cc0",
    "commercial_stock_suspected",
    "platform_music_suspected",
    "unknown",
})

ASSET_REPRESENTATIONS: frozenset[str] = frozenset({
    "embedded_original",
    "flattened_crop",
    "estimated_alpha_cutout",
    "audio_stem_or_slice",
    "text_overlay",
    "template_cluster",
})

TRACK_REGISTRY_V2: dict[str, dict[str, str]] = {
    "segments": {
        "index": "1",
        "label": "结构段落",
        "source": "agent_judgment",
        "unit": "segment_span",
        "null_rule": "empty_list_before_review",
    },
    "visual_change_curve": {
        "index": "2",
        "label": "画面变化 / 切镜密度",
        "source": "tool_measured",
        "unit": "events_per_min",
        "null_rule": "zero_when_static",
    },
    "motion_intensity_curve": {
        "index": "3",
        "label": "镜内动效 / 光流强度",
        "source": "tool_measured",
        "unit": "normalized_0_100",
        "null_rule": "null_when_features_missing",
    },
    "speech_rate_curve": {
        "index": "4",
        "label": "口播语速",
        "source": "tool_measured",
        "unit": "chars_per_min",
        "null_rule": "zero_when_silent",
    },
    "prosody_pitch_curve": {
        "index": "5",
        "label": "语调起伏 (F0)",
        "source": "tool_measured",
        "unit": "hz",
        "null_rule": "null_when_unvoiced",
    },
    "pauses": {
        "index": "6",
        "label": "气口停顿",
        "source": "tool_measured",
        "unit": "seconds",
        "null_rule": "empty_when_no_pauses",
    },
    "audio_energy_curve": {
        "index": "7",
        "label": "音频能量 / 响度包络",
        "source": "tool_measured",
        "unit": "dbfs",
        "null_rule": "null_when_no_audio",
    },
    "music_and_beats": {
        "index": "8",
        "label": "配乐段落 / 节拍点",
        "source": "tool_measured",
        "unit": "seconds",
        "null_rule": "empty_when_no_music",
    },
    "sfx_and_text_density": {
        "index": "9",
        "label": "音效事件 / 屏幕新文字密度",
        "source": "tool_measured",
        "unit": "events_per_min",
        "null_rule": "zero_when_none",
    },
    "highlights_and_rehooks": {
        "index": "10",
        "label": "高光峰值 / 反转与再钩点",
        "source": "hybrid_measured_and_agent",
        "unit": "timestamp_s",
        "null_rule": "empty_when_none",
    },
}

CV_FEATURE_REGISTRY_V2: dict[str, dict[str, str]] = {
    "flow_median": {"unit": "px_per_frame", "group": "motion"},
    "flow_p90": {"unit": "px_per_frame", "group": "motion"},
    "pan_px_per_s": {"unit": "px_per_s", "group": "camera"},
    "pan_dir_deg": {"unit": "degrees", "group": "camera"},
    "zoom_per_s": {"unit": "ratio_per_s", "group": "camera"},
    "radial_zoom_per_s": {"unit": "ratio_per_s", "group": "camera"},
    "net_zoom_pct": {"unit": "percent", "group": "camera"},
    "rot_deg_per_s": {"unit": "deg_per_s", "group": "camera"},
    "parallax_score": {"unit": "score_0_1", "group": "camera"},
    "kenburns_score": {"unit": "score_0_1", "group": "camera"},
    "local_motion_ratio": {"unit": "ratio_0_1", "group": "motion"},
    "dup_ratio": {"unit": "ratio_0_1", "group": "cadence"},
    "face_presence": {"unit": "ratio_0_1", "group": "subject"},
    "face_area": {"unit": "ratio_0_1", "group": "subject"},
    "edge_density": {"unit": "ratio_0_1", "group": "texture"},
    "axis_edge_ratio": {"unit": "ratio_0_1", "group": "texture"},
    "noise_sigma": {"unit": "luma_std", "group": "texture"},
}


def utc_now_iso() -> str:
    """Return canonical UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sec_to_us(seconds: float | None) -> int:
    """Convert seconds to canonical non-negative integer microseconds."""
    if seconds is None:
        return 0
    val = float(seconds)
    if not math.isfinite(val) or val < 0.0:
        return 0
    return round(val * 1_000_000)


def us_to_sec(us: float | None) -> float:
    """Convert integer microseconds back to rounded seconds."""
    if us is None:
        return 0.0
    return round(float(us) / 1_000_000.0, 4)


def make_media_id(sha256_or_seed: str) -> str:
    """Return a deterministic short media scope ID (e.g. `m_a99d119b90b7`)."""
    cleaned = "".join(ch for ch in str(sha256_or_seed or "").lower() if ch in "0123456789abcdef")
    if len(cleaned) >= 12:
        return f"m_{cleaned[:12]}"
    digest = hashlib.sha256(str(sha256_or_seed or "unknown").encode("utf-8")).hexdigest()[:12]
    return f"m_{digest}"


def scoped_id(media_id: str, prefix: str, index: int | str) -> str:
    """Scope shot, asset, track, or event IDs to a specific media_id."""
    if isinstance(index, int):
        suffix = f"{index:03d}"
    else:
        suffix = str(index).strip()
    return f"{media_id}:{prefix}_{suffix}"


def make_interval(start_s: float, end_s: float) -> dict[str, Any]:
    """Build a canonical half-open [start, end) interval with integer microseconds."""
    s_us = sec_to_us(start_s)
    e_us = max(s_us, sec_to_us(end_s))
    return {
        "start_s": round(s_us / 1_000_000.0, 3),
        "end_s": round(e_us / 1_000_000.0, 3),
        "duration_s": round((e_us - s_us) / 1_000_000.0, 3),
        "start_us": s_us,
        "end_us": e_us,
        "half_open": True,
    }


def normalize_source_status(val: str | None) -> str:
    """Clamp source provenance status to the frozen enum."""
    s = str(val or "").strip()
    return s if s in SOURCE_STATUS_VALUES else "unknown"


def normalize_rights_status(val: str | None) -> str:
    """Clamp rights status to the frozen enum (never assume cleared)."""
    s = str(val or "").strip()
    return s if s in RIGHTS_STATUS_VALUES else "unknown"


def build_run_envelope(
    *,
    run_id: str,
    mode: str,
    sha256: str,
    duration_s: float,
    fps: float = 30.0,
    width: int = 0,
    height: int = 0,
    source_map: dict[str, Any] | None = None,
    title: str = "",
    original_source: str = "",
) -> dict[str, Any]:
    """Build the top-level Run envelope shared across all v2.0 JSON files."""
    media_id = make_media_id(sha256 or run_id)
    dur_us = sec_to_us(duration_s)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "run_id": run_id,
        "mode": mode,
        "media_id": media_id,
        "sha256": str(sha256 or ""),
        "title": title,
        "original_source": original_source,
        "duration_s": round(dur_us / 1_000_000.0, 3),
        "duration_us": dur_us,
        "fps": round(float(fps or 30.0), 3),
        "resolution": {"width": int(width), "height": int(height)},
        "source_map": source_map or {},
    }


def relative_posix(path: Path, base: Path) -> str:
    """Return a stable forward-slash relative path when inside base, else POSIX path."""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
