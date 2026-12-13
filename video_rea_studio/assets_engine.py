"""Visual template clustering, full Asset BOM extraction, pHash crop dedup, and asset contact sheet.

All outputs strictly tag measured/deterministic provenance (`evidence_origin: "tool_measured"`)
and never claim verified source or cleared rights when upstream provenance is unknown.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from video_rea_studio.v2_schema import (
    SCHEMA_VERSION,
    make_interval,
    make_media_id,
    normalize_rights_status,
    normalize_source_status,
    relative_posix,
    scoped_id,
)
from video_rea_studio.visuals import load_font

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_DCT32_MATRIX: np.ndarray | None = None

_TEMPLATE_COSINE_THRESHOLD = 0.92
_PHASH_HAMMING_THRESHOLD = 6
_FLAT_STD_THRESHOLD = 1.8
_FLAT_RGB_DIST_THRESHOLD = 32.0
_SFX_ANCHOR_TOLERANCE_S = 0.35


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else default
    if isinstance(val, str):
        try:
            f = float(val.strip())
            return f if math.isfinite(f) else default
        except ValueError:
            return default
    return default


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val):
        return round(val)
    if isinstance(val, str):
        try:
            return round(float(val.strip()))
        except ValueError:
            return default
    return default


def _normalize_hex(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip().lower()
    if _HEX_RE.match(s):
        return s
    return None


def _truncate(text: str, max_chars: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(1, max_chars - 1)] + "…"


def _dct_matrix(n: int = 32) -> np.ndarray:
    global _DCT32_MATRIX
    if n == 32 and _DCT32_MATRIX is not None:
        return _DCT32_MATRIX
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos((np.pi / n) * (i + 0.5) * k)
    mat[0, :] *= math.sqrt(1.0 / n)
    mat[1:, :] *= math.sqrt(2.0 / n)
    if n == 32:
        _DCT32_MATRIX = mat
    return mat


def compute_image_phash(image_path: Path) -> tuple[int, tuple[float, float, float], float] | None:
    """Compute a 64-bit 8x8 DCT perceptual hash, mean RGB, and grayscale std via PIL + numpy."""
    if not image_path.is_file():
        return None
    try:
        with Image.open(image_path) as im:
            rgb_img = im.convert("RGB")
            rgb_small = rgb_img.resize((32, 32), Image.Resampling.LANCZOS)
            rgb_arr = np.asarray(rgb_small, dtype=np.float64)
            mean_rgb = (
                float(rgb_arr[:, :, 0].mean()),
                float(rgb_arr[:, :, 1].mean()),
                float(rgb_arr[:, :, 2].mean()),
            )
            gray_arr = np.asarray(rgb_small.convert("L"), dtype=np.float64)
    except OSError:
        return None

    gray_std = float(gray_arr.std())
    dct_m = _dct_matrix(32)
    dct_2d = dct_m @ gray_arr @ dct_m.T
    low = dct_2d[:8, :8].flatten()
    ac_vals = low[1:]
    med = float(np.median(ac_vals))

    bits = 0
    for idx in range(64):
        bit = 1 if (idx > 0 and low[idx] > med) else 0
        bits = (bits << 1) | bit
    return bits, mean_rgb, gray_std


def hamming_distance(h1: int, h2: int) -> int:
    """Compute Hamming distance between two 64-bit integer hashes."""
    return (h1 ^ h2).bit_count()


def _rgb_distance(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2)


def _resolve_asset_file(ref: Any, run_dir: Path) -> Path | None:
    if not isinstance(ref, str) or not ref.strip():
        return None
    raw = ref.strip()
    candidates = [
        run_dir / "rea" / raw,
        run_dir / raw,
        run_dir / "rea" / "stems" / raw,
        run_dir / "rea" / "sfx" / raw,
        run_dir / "rea" / "frames" / raw,
    ]
    p_raw = Path(raw)
    if p_raw.is_absolute():
        candidates.insert(0, p_raw)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def _rel_if_exists(path: Path | None, run_dir: Path) -> str | None:
    if path is None or not path.is_file():
        return None
    return relative_posix(path, run_dir)


def _extract_bg_signature(shot: dict[str, Any]) -> np.ndarray | None:
    aspects = shot.get("aspects")
    editing = aspects.get("editing") if isinstance(aspects, dict) else None
    raw: Any = None
    if isinstance(editing, dict):
        if editing.get("bg_signature") is not None:
            raw = editing.get("bg_signature")
        else:
            measured = editing.get("measured")
            if isinstance(measured, dict):
                raw = measured.get("bg_signature")
    if raw is None:
        raw = shot.get("bg_signature")
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return None
    vals: list[float] = []
    for item in raw:
        if isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(float(item)):
            vals.append(float(item))
        else:
            return None
    return np.asarray(vals, dtype=np.float64)


def _bg_signature_cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0
    has_sentinel = (
        bool(np.any(a == -1.0) or np.any(b == -1.0))
        and bool(np.max(a) > 1.0 or np.max(b) > 1.0)
        and bool(np.min(a) >= -1.0 and np.min(b) >= -1.0)
    )
    if has_sentinel:
        mask = (a >= 0.0) & (b >= 0.0)
        min_shared = max(3, math.ceil(0.15 * a.size))
        if int(np.sum(mask)) < min_shared:
            return 0.0
        va = a[mask]
        vb = b[mask]
    else:
        va = a
        vb = b
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _update_masked_centroid(vectors: list[np.ndarray]) -> np.ndarray:
    arr = np.stack(vectors, axis=0)
    has_sentinel = bool(np.any(arr == -1.0)) and bool(np.max(arr) > 1.0) and bool(np.min(arr) >= -1.0)
    if not has_sentinel:
        return np.mean(arr, axis=0)
    valid = arr >= 0.0
    counts = np.sum(valid, axis=0)
    sums = np.sum(np.where(valid, arr, 0.0), axis=0)
    centroid = np.full(arr.shape[1], -1.0, dtype=np.float64)
    nonzero = counts > 0
    centroid[nonzero] = sums[nonzero] / counts[nonzero]
    return centroid


def _extract_shot_production_label(shot: dict[str, Any]) -> str:
    review = shot.get("review")
    if isinstance(review, dict) and review.get("label"):
        return str(review["label"]).strip()
    if shot.get("production_label"):
        return str(shot["production_label"]).strip()
    base = shot.get("base")
    if isinstance(base, dict) and base.get("label"):
        return str(base["label"]).strip()
    repl = shot.get("replication")
    if isinstance(repl, dict) and repl.get("label"):
        return str(repl["label"]).strip()
    det = shot.get("deterministic")
    if isinstance(det, dict) and isinstance(det.get("probs"), dict) and det["probs"]:
        best_k = max(det["probs"].items(), key=lambda kv: _safe_float(kv[1], 0.0))[0]
        return str(best_k).strip()
    return "unknown"


def _extract_shot_palette(
    shot: dict[str, Any],
    scene_items_for_shot: list[dict[str, Any]],
    bg_sig: np.ndarray | None,
) -> tuple[str, list[str]]:
    palette: list[str] = []
    seen: set[str] = set()

    def _push(val: Any) -> None:
        hx = _normalize_hex(val)
        if hx and hx not in seen:
            seen.add(hx)
            palette.append(hx)

    _push(shot.get("dominant_ground_hex"))
    _push(shot.get("ground"))
    for sc in scene_items_for_shot:
        measure = sc.get("measure")
        if isinstance(measure, dict):
            _push(measure.get("ground"))
            for col in measure.get("colours") or []:
                if isinstance(col, dict):
                    _push(col.get("hex"))
                else:
                    _push(col)

    motion = shot.get("motion")
    if isinstance(motion, dict):
        for ev in motion.get("events") or []:
            if isinstance(ev, dict):
                _push(ev.get("colour"))
        for st in motion.get("static") or []:
            if isinstance(st, dict):
                _push(st.get("colour"))

    if not palette and bg_sig is not None and bg_sig.size >= 3 and bg_sig.size % 3 == 0:
        triplets = bg_sig.reshape(-1, 3)
        valid = triplets[np.all((triplets >= 0.0) & (triplets <= 255.0), axis=1)]
        if valid.size > 0 and float(np.max(valid)) > 1.0:
            med_rgb = np.median(valid, axis=0)
            hx = f"#{round(float(med_rgb[0])):02x}{round(float(med_rgb[1])):02x}{round(float(med_rgb[2])):02x}"
            _push(hx)

    dominant_ground = palette[0] if palette else "#000000"
    return dominant_ground, palette[:5]


def _pick_shot_image(shot: dict[str, Any], run_dir: Path) -> Path | None:
    assets = shot.get("assets")
    refs: list[Any] = []
    if isinstance(assets, dict):
        refs.extend([
            assets.get("first_frame"),
            assets.get("mid_frame"),
            assets.get("sheet"),
            assets.get("strip"),
            assets.get("last_frame"),
        ])
    refs.extend([
        shot.get("first_frame"),
        shot.get("mid_frame"),
        shot.get("frame"),
        shot.get("strip"),
    ])
    for ref in refs:
        found = _resolve_asset_file(ref, run_dir)
        if found is not None:
            return found
    return None


def cluster_visual_templates(
    shots: list[dict[str, Any]],
    *,
    media_id: str,
    run_dir: Path,
    scenes_by_shot: dict[int, list[dict[str, Any]]] | None = None,
    cosine_threshold: float = _TEMPLATE_COSINE_THRESHOLD,
) -> list[dict[str, Any]]:
    """Cluster shots into recurring visual templates (`T1..Tk`) using bg_signature cosine or fallback."""
    scenes_map = scenes_by_shot or {}
    if not shots:
        return []

    sig_clusters: list[dict[str, Any]] = []
    fallback_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for idx, shot in enumerate(shots):
        if not isinstance(shot, dict):
            continue
        shot_index = _safe_int(shot.get("index"), idx + 1)
        start_s = _safe_float(shot.get("start"), 0.0)
        end_s = max(start_s, _safe_float(shot.get("end"), start_s))
        dur_s = max(0.0, _safe_float(shot.get("duration"), end_s - start_s))
        bg_sig = _extract_bg_signature(shot)
        prod_label = _extract_shot_production_label(shot)
        dom_ground, palette = _extract_shot_palette(shot, scenes_map.get(shot_index, []), bg_sig)
        img_path = _pick_shot_image(shot, run_dir)

        rec = {
            "shot": shot,
            "shot_index": shot_index,
            "shot_id": scoped_id(media_id, "shot", shot_index),
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": dur_s,
            "production_label": prod_label,
            "dominant_ground_hex": dom_ground,
            "palette": palette,
            "image_path": img_path,
            "bg_sig": bg_sig,
        }

        if bg_sig is not None:
            best_ci = -1
            best_sim = -1.0
            for ci, cl in enumerate(sig_clusters):
                sim = _bg_signature_cosine(bg_sig, cl["centroid"])
                if sim > best_sim:
                    best_sim = sim
                    best_ci = ci
            if best_ci >= 0 and best_sim >= cosine_threshold:
                cl = sig_clusters[best_ci]
                cl["members"].append(rec)
                cl["vectors"].append(bg_sig)
                cl["centroid"] = _update_masked_centroid(cl["vectors"])
            else:
                sig_clusters.append({
                    "members": [rec],
                    "vectors": [bg_sig],
                    "centroid": bg_sig.copy(),
                    "method": "bg_signature_cosine",
                })
        else:
            fallback_groups[(prod_label, dom_ground)].append(rec)

    raw_clusters: list[dict[str, Any]] = []
    for cl in sig_clusters:
        raw_clusters.append({"members": cl["members"], "method": cl["method"]})
    for fb_members in fallback_groups.values():
        raw_clusters.append({"members": fb_members, "method": "fallback_label_ground"})

    raw_clusters.sort(
        key=lambda c: (
            -len(c["members"]),
            -sum(m["duration_s"] for m in c["members"]),
            min(m["shot_index"] for m in c["members"]),
        )
    )

    templates: list[dict[str, Any]] = []
    for rank, cl in enumerate(raw_clusters, start=1):
        members: list[dict[str, Any]] = sorted(cl["members"], key=lambda m: m["shot_index"])
        label_counts = Counter(m["production_label"] for m in members)
        dominant_label = label_counts.most_common(1)[0][0] if label_counts else "unknown"

        pal_counts: Counter[str] = Counter()
        for m in members:
            for hx in m["palette"]:
                pal_counts[hx] += 1
        dominant_palette = [hx for hx, _ in pal_counts.most_common(5)]

        # Prefer member with existing image on disk, longest duration, earliest index.
        exemplar = min(
            members,
            key=lambda m: (0 if m["image_path"] is not None else 1, -m["duration_s"], m["shot_index"]),
        )

        exemplar_shot = exemplar["shot"]
        repl = exemplar_shot.get("replication") if isinstance(exemplar_shot.get("replication"), dict) else {}
        exemplar_img_rel = _rel_if_exists(exemplar["image_path"], run_dir)

        verified_rights: str | None = None
        verified_source: str | None = None
        material = exemplar_shot.get("material")
        if isinstance(material, dict):
            if material.get("rights_status"):
                verified_rights = str(material.get("rights_status"))
            if material.get("source_status"):
                verified_source = str(material.get("source_status"))

        total_dur = round(sum(m["duration_s"] for m in members), 3)
        recreation_refs: dict[str, Any] = {
            "exemplar_shot_id": exemplar["shot_id"],
            "exemplar_image": exemplar_img_rel,
            "rule": repl.get("rule"),
            "route": list(repl.get("route") or []) if isinstance(repl.get("route"), list) else [],
            "dominant_palette": dominant_palette,
            "member_intervals": [make_interval(m["start_s"], m["end_s"]) for m in members],
        }

        templates.append({
            "asset_id": scoped_id(media_id, "tpl", rank),
            "display_alias": f"T{rank}",
            "kind": "visual_template",
            "representation": "template_cluster",
            "member_shot_ids": [m["shot_id"] for m in members],
            "member_shot_indices": [m["shot_index"] for m in members],
            "occurrence_count": len(members),
            "total_duration_s": total_dur,
            "exemplar_shot_index": exemplar["shot_index"],
            "exemplar_image": exemplar_img_rel,
            "dominant_palette": dominant_palette,
            "production_label": dominant_label,
            "source_status": normalize_source_status(verified_source or "inferred_signal"),
            "rights_status": normalize_rights_status(verified_rights or "unknown"),
            "recreation_refs": recreation_refs,
            "clustering_method": cl["method"],
            "evidence_origin": "tool_measured",
        })

    return templates


def _load_scenes_json(run_dir: Path) -> tuple[list[dict[str, Any]], bool]:
    scenes_path = run_dir / "rea" / "frames" / "scenes.json"
    if not scenes_path.is_file():
        return [], False
    try:
        raw = json.loads(scenes_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], False
    if isinstance(raw, dict) and isinstance(raw.get("scenes"), list):
        return [item for item in raw["scenes"] if isinstance(item, dict)], True
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)], True
    return [], True


def _extract_embedded_assets(
    shots: list[dict[str, Any]],
    *,
    media_id: str,
    run_dir: Path,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    idx_counter = 0
    for s_idx, shot in enumerate(shots):
        if not isinstance(shot, dict):
            continue
        embedded = shot.get("embedded_assets")
        if not isinstance(embedded, list) or not embedded:
            continue
        shot_index = _safe_int(shot.get("index"), s_idx + 1)
        shot_id = scoped_id(media_id, "shot", shot_index)
        start_s = _safe_float(shot.get("start"), 0.0)
        end_s = max(start_s, _safe_float(shot.get("end"), start_s))
        shot_img = _pick_shot_image(shot, run_dir)

        for item in embedded:
            if not isinstance(item, dict):
                continue
            idx_counter += 1
            crop_file = _resolve_asset_file(item.get("crop") or item.get("image"), run_dir)
            img_rel = _rel_if_exists(crop_file or shot_img, run_dir)
            real_mat = item.get("real_material")
            rep = "embedded_original" if real_mat is True else "flattened_crop"
            interval = make_interval(start_s, end_s)
            out.append({
                "asset_id": scoped_id(media_id, "emb", idx_counter),
                "display_alias": f"EMB{idx_counter:02d}",
                "kind": "embedded_asset",
                "sub_kind": str(item.get("kind") or "embedded_asset"),
                "kind_zh": str(item.get("kind_zh") or "嵌入素材"),
                "representation": rep,
                "shot_id": shot_id,
                "shot_index": shot_index,
                "interval": interval,
                "bbox": item.get("bbox"),
                "area": round(_safe_float(item.get("area"), 0.0), 4),
                "moving": bool(item.get("moving")),
                "evidence": str(item.get("evidence") or ""),
                "real_material": real_mat,
                "image": img_rel,
                "occurrence_count": 1,
                "occurrences": [{"shot_id": shot_id, "shot_index": shot_index, "interval": interval}],
                "source_status": normalize_source_status("inferred_signal"),
                "rights_status": normalize_rights_status("unknown"),
                "evidence_origin": "tool_measured",
            })
    return out


def _extract_sticker_overlays(
    rea_breakdown: dict[str, Any],
    *,
    media_id: str,
    run_dir: Path,
    duration_s: float,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    idx_counter = 0
    packaging = rea_breakdown.get("packaging")
    stickers = packaging.get("stickers") if isinstance(packaging, dict) else []
    if isinstance(stickers, list):
        for item in stickers:
            if not isinstance(item, dict):
                continue
            idx_counter += 1
            t0 = _safe_float(item.get("t0"), 0.0)
            t1 = max(t0, _safe_float(item.get("t1"), t0))
            img_file = _resolve_asset_file(item.get("image"), run_dir)
            img_rel = _rel_if_exists(img_file, run_dir)
            interval = make_interval(t0, t1)
            raw_id = str(item.get("id") or f"sticker_{idx_counter:02d}")
            out.append({
                "asset_id": scoped_id(media_id, "stk", idx_counter),
                "display_alias": raw_id,
                "source_sticker_id": raw_id,
                "kind": "sticker_overlay",
                "sub_kind": str(item.get("kind") or "sticker"),
                "kind_zh": str(item.get("kind_zh") or "贴纸叠加"),
                "representation": "flattened_crop",
                "interval": interval,
                "t0": round(t0, 3),
                "t1": round(t1, 3),
                "bbox": item.get("bbox"),
                "animated": bool(item.get("animated")),
                "looping": bool(item.get("looping")),
                "crosses_cut": bool(item.get("crosses_cut")),
                "persistent": bool(item.get("persistent")),
                "in_picture": item.get("in_picture"),
                "in_picture_why": item.get("in_picture_why"),
                "image": img_rel,
                "occurrence_count": 1,
                "occurrences": [{"interval": interval, "bbox": item.get("bbox")}],
                "source_status": normalize_source_status("inferred_signal"),
                "rights_status": normalize_rights_status("unknown"),
                "evidence_origin": "tool_measured",
            })

    global_layers = rea_breakdown.get("global_layers")
    gl_boxes = global_layers.get("boxes") if isinstance(global_layers, dict) else []
    if isinstance(gl_boxes, list):
        for b_idx, box_item in enumerate(gl_boxes, start=1):
            bbox: Any = None
            label = f"global_box_{b_idx:02d}"
            img_rel = None
            if isinstance(box_item, dict):
                bbox = box_item.get("bbox") or box_item.get("box")
                label = str(box_item.get("id") or box_item.get("label") or label)
                img_rel = _rel_if_exists(_resolve_asset_file(box_item.get("image"), run_dir), run_dir)
            elif isinstance(box_item, (list, tuple)) and len(box_item) == 4:
                bbox = list(box_item)
            else:
                continue
            idx_counter += 1
            interval = make_interval(0.0, max(0.0, duration_s))
            out.append({
                "asset_id": scoped_id(media_id, "stk", idx_counter),
                "display_alias": label,
                "source_sticker_id": label,
                "kind": "sticker_overlay",
                "sub_kind": "global_layer_box",
                "kind_zh": "全局常驻图层",
                "representation": "flattened_crop",
                "interval": interval,
                "t0": 0.0,
                "t1": round(max(0.0, duration_s), 3),
                "bbox": bbox,
                "animated": False,
                "looping": False,
                "crosses_cut": True,
                "persistent": True,
                "in_picture": False,
                "in_picture_why": "detected in global_layers.boxes across full timeline",
                "image": img_rel,
                "occurrence_count": 1,
                "occurrences": [{"interval": interval, "bbox": bbox}],
                "source_status": normalize_source_status("inferred_signal"),
                "rights_status": normalize_rights_status("unknown"),
                "evidence_origin": "tool_measured",
            })
    return out


def _extract_motion_and_static_assets(
    shots: list[dict[str, Any]],
    *,
    media_id: str,
    run_dir: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Extract motion_element and static_graphic assets with PIL+numpy 8x8 DCT pHash deduplication."""
    raw_items: list[dict[str, Any]] = []
    for s_idx, shot in enumerate(shots):
        if not isinstance(shot, dict):
            continue
        motion = shot.get("motion")
        if not isinstance(motion, dict):
            continue
        shot_index = _safe_int(shot.get("index"), s_idx + 1)
        shot_id = scoped_id(media_id, "shot", shot_index)
        s_start = _safe_float(shot.get("start"), 0.0)
        s_end = max(s_start, _safe_float(shot.get("end"), s_start))

        for ev in motion.get("events") or []:
            if not isinstance(ev, dict):
                continue
            t0 = _safe_float(ev.get("t0"), s_start)
            t1 = max(t0, _safe_float(ev.get("t1"), t0))
            crop_file = _resolve_asset_file(ev.get("crop"), run_dir)
            raw_items.append({
                "kind": "motion_element",
                "shot_id": shot_id,
                "shot_index": shot_index,
                "interval": make_interval(t0, t1),
                "t0": round(t0, 3),
                "t1": round(t1, 3),
                "box": ev.get("box"),
                "colour": _normalize_hex(ev.get("colour")) or ev.get("colour"),
                "sub_kind": str(ev.get("kind") or "change"),
                "easing": ev.get("easing"),
                "slide": ev.get("slide"),
                "sweep": ev.get("sweep"),
                "scale": ev.get("scale"),
                "shape": None,
                "crop_raw": ev.get("crop"),
                "crop_file": crop_file,
                "crop_rel": _rel_if_exists(crop_file, run_dir),
            })

        for st in motion.get("static") or []:
            if not isinstance(st, dict):
                continue
            crop_file = _resolve_asset_file(st.get("crop"), run_dir)
            raw_items.append({
                "kind": "static_graphic",
                "shot_id": shot_id,
                "shot_index": shot_index,
                "interval": make_interval(s_start, s_end),
                "t0": round(s_start, 3),
                "t1": round(s_end, 3),
                "box": st.get("box"),
                "colour": _normalize_hex(st.get("colour")) or st.get("colour"),
                "sub_kind": str(st.get("shape") or "static_graphic"),
                "easing": None,
                "slide": None,
                "sweep": None,
                "scale": None,
                "shape": st.get("shape"),
                "crop_raw": st.get("crop"),
                "crop_file": crop_file,
                "crop_rel": _rel_if_exists(crop_file, run_dir),
            })

    groups: list[dict[str, Any]] = []
    phash_cache: dict[Path, tuple[int, tuple[float, float, float], float] | None] = {}
    dedup_saved = 0

    for item in raw_items:
        item_crop_file: Path | None = item["crop_file"]
        phash_info: tuple[int, tuple[float, float, float], float] | None = None
        if item_crop_file is not None:
            if item_crop_file not in phash_cache:
                phash_cache[item_crop_file] = compute_image_phash(item_crop_file)
            phash_info = phash_cache[item_crop_file]

        matched_group: dict[str, Any] | None = None
        if phash_info is not None:
            bits, mean_rgb, gray_std = phash_info
            for grp in groups:
                if grp["kind"] != item["kind"] or grp["phash_int"] is None:
                    continue
                if hamming_distance(bits, grp["phash_int"]) <= _PHASH_HAMMING_THRESHOLD:
                    # Guard against flat solid-color crops colliding on zero AC DCT coefficients.
                    if (
                        (gray_std < _FLAT_STD_THRESHOLD or grp["gray_std"] < _FLAT_STD_THRESHOLD)
                        and _rgb_distance(mean_rgb, grp["mean_rgb"]) > _FLAT_RGB_DIST_THRESHOLD
                    ):
                        continue
                    matched_group = grp
                    break
        elif item["crop_raw"]:
            for grp in groups:
                if grp["kind"] == item["kind"] and grp["crop_raw"] == item["crop_raw"]:
                    matched_group = grp
                    break

        occ = {
            "shot_id": item["shot_id"],
            "shot_index": item["shot_index"],
            "interval": item["interval"],
            "box": item["box"],
            "colour": item["colour"],
            "crop": item["crop_rel"],
            "sub_kind": item["sub_kind"],
            "easing": item["easing"],
            "slide": item["slide"],
            "sweep": item["sweep"],
            "scale": item["scale"],
            "shape": item["shape"],
        }

        if matched_group is not None:
            matched_group["occurrences"].append(occ)
            dedup_saved += 1
        else:
            groups.append({
                "kind": item["kind"],
                "phash_int": phash_info[0] if phash_info is not None else None,
                "mean_rgb": phash_info[1] if phash_info is not None else (0.0, 0.0, 0.0),
                "gray_std": phash_info[2] if phash_info is not None else 0.0,
                "crop_raw": item["crop_raw"],
                "image": item["crop_rel"],
                "colour": item["colour"],
                "sub_kind": item["sub_kind"],
                "shape": item["shape"],
                "easing": item["easing"],
                "slide": item["slide"],
                "sweep": item["sweep"],
                "scale": item["scale"],
                "box": item["box"],
                "occurrences": [occ],
            })

    out: list[dict[str, Any]] = []
    mot_idx = 0
    stg_idx = 0
    for grp in groups:
        if grp["kind"] == "motion_element":
            mot_idx += 1
            aid = scoped_id(media_id, "mot", mot_idx)
            alias = f"MOT{mot_idx:02d}"
        else:
            stg_idx += 1
            aid = scoped_id(media_id, "stg", stg_idx)
            alias = f"STG{stg_idx:02d}"

        ph_int = grp["phash_int"]
        out.append({
            "asset_id": aid,
            "display_alias": alias,
            "kind": grp["kind"],
            "sub_kind": grp["sub_kind"],
            "representation": "flattened_crop",
            "image": grp["image"],
            "phash": f"{ph_int:016x}" if ph_int is not None else None,
            "colour": grp["colour"],
            "shape": grp["shape"],
            "easing": grp["easing"],
            "slide": grp["slide"],
            "sweep": grp["sweep"],
            "scale": grp["scale"],
            "box": grp["box"],
            "occurrence_count": len(grp["occurrences"]),
            "occurrences": grp["occurrences"],
            "source_status": normalize_source_status("inferred_signal"),
            "rights_status": normalize_rights_status("unknown"),
            "evidence_origin": "tool_measured",
        })
    return out, dedup_saved


def _extract_rgba_layer_scenes(
    scenes: list[dict[str, Any]],
    *,
    media_id: str,
    run_dir: Path,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, sc in enumerate(scenes, start=1):
        sc_id = str(sc.get("id") or f"scene_{idx:02d}")
        shot_idx = _safe_int(sc.get("shot"), 0)
        start_s = _safe_float(sc.get("start"), 0.0)
        end_s = max(start_s, _safe_float(sc.get("end"), start_s))
        frames = _as_dict(sc.get("frames"))
        measure = _as_dict(sc.get("measure"))

        layer_file = _resolve_asset_file(frames.get("layer"), run_dir)
        mid_file = _resolve_asset_file(frames.get("mid"), run_dir)
        interval = make_interval(start_s, end_s)

        out.append({
            "asset_id": scoped_id(media_id, "lyr", idx),
            "display_alias": sc_id,
            "scene_id": sc_id,
            "kind": "rgba_layer_scene",
            "representation": "estimated_alpha_cutout",
            "shot_index": shot_idx if shot_idx > 0 else None,
            "shot_id": scoped_id(media_id, "shot", shot_idx) if shot_idx > 0 else None,
            "interval": interval,
            "layer_image": _rel_if_exists(layer_file, run_dir),
            "mid_image": _rel_if_exists(mid_file, run_dir),
            "image": _rel_if_exists(layer_file or mid_file, run_dir),
            "ground": _normalize_hex(measure.get("ground")) or measure.get("ground"),
            "glow": measure.get("glow"),
            "colours": measure.get("colours") or [],
            "pieces": _safe_int(measure.get("pieces"), 0),
            "cover": round(_safe_float(measure.get("cover"), 0.0), 4),
            "motion": sc.get("motion"),
            "occurrence_count": 1,
            "occurrences": [{"interval": interval, "shot_index": shot_idx if shot_idx > 0 else None}],
            "source_status": normalize_source_status("inferred_signal"),
            "rights_status": normalize_rights_status("unknown"),
            "evidence_origin": "tool_measured",
        })
    return out


def _extract_sfx_motifs(
    rea_breakdown: dict[str, Any],
    *,
    media_id: str,
    run_dir: Path,
) -> list[dict[str, Any]]:
    audio_plan = rea_breakdown.get("audio_plan")
    packaging = rea_breakdown.get("packaging")
    sfx_groups = audio_plan.get("sfx_groups") if isinstance(audio_plan, dict) else []
    sfx_anchored = packaging.get("sfx_anchored") if isinstance(packaging, dict) else []
    anchored_list = [a for a in (sfx_anchored or []) if isinstance(a, dict)]

    sound_sources = rea_breakdown.get("sound_sources")
    sfx_prov = sound_sources.get("sfx") if isinstance(sound_sources, dict) else None
    sfx_source_status = _derive_audio_source_status(sfx_prov)

    def _match_anchor(t_val: float) -> str | None:
        best_label: str | None = None
        best_dt = _SFX_ANCHOR_TOLERANCE_S + 1e-9
        for anc in anchored_list:
            dt = abs(_safe_float(anc.get("t"), -999.0) - t_val)
            if dt <= best_dt:
                lbl = str(anc.get("anchor") or "").strip()
                if lbl:
                    best_dt = dt
                    best_label = lbl
        return best_label

    motifs: list[dict[str, Any]] = []
    if isinstance(sfx_groups, list) and sfx_groups:
        for idx, grp in enumerate(sfx_groups, start=1):
            if not isinstance(grp, dict):
                continue
            gid = str(grp.get("id") or f"F{idx}")
            sfx_type = str(grp.get("type") or "sfx")
            raw_times = grp.get("times")
            times = [round(_safe_float(t, 0.0), 3) for t in raw_times] if isinstance(raw_times, list) else []
            clip_file = _resolve_asset_file(grp.get("clip"), run_dir)
            clip_rel = _rel_if_exists(clip_file, run_dir)

            occs: list[dict[str, Any]] = []
            trigger_labels: list[str] = []
            seen_triggers: set[str] = set()
            for t_val in times:
                trig = _match_anchor(t_val)
                if trig and trig not in seen_triggers:
                    seen_triggers.add(trig)
                    trigger_labels.append(trig)
                occs.append({
                    "t": t_val,
                    "interval": make_interval(t_val, t_val + 0.15),
                    "trigger_label": trig,
                })

            count = max(len(times), _safe_int(grp.get("count"), len(times)))
            motifs.append({
                "asset_id": scoped_id(media_id, "sfx", idx),
                "display_alias": gid,
                "motif_id": gid,
                "kind": "sfx_motif",
                "sfx_type": sfx_type,
                "representation": "audio_stem_or_slice",
                "count": count,
                "occurrence_count": count,
                "times": times,
                "clip": clip_rel,
                "in_scene": bool(grp.get("in_scene")),
                "trigger_labels": trigger_labels,
                "occurrences": occs,
                "source_status": sfx_source_status,
                "rights_status": normalize_rights_status("unknown"),
                "evidence_origin": "tool_measured",
            })
    elif anchored_list:
        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for anc in anchored_list:
            by_type[str(anc.get("type") or "sfx")].append(anc)
        for idx, (sfx_type, items) in enumerate(sorted(by_type.items()), start=1):
            times = [round(_safe_float(it.get("t"), 0.0), 3) for it in items]
            triggers = list(dict.fromkeys(str(it.get("anchor") or "").strip() for it in items if it.get("anchor")))
            occs = [
                {
                    "t": round(_safe_float(it.get("t"), 0.0), 3),
                    "interval": make_interval(_safe_float(it.get("t"), 0.0), _safe_float(it.get("t"), 0.0) + max(0.05, _safe_float(it.get("dur"), 0.15))),
                    "trigger_label": str(it.get("anchor") or "").strip() or None,
                }
                for it in items
            ]
            motifs.append({
                "asset_id": scoped_id(media_id, "sfx", idx),
                "display_alias": f"F{idx}",
                "motif_id": f"F{idx}",
                "kind": "sfx_motif",
                "sfx_type": sfx_type,
                "representation": "audio_stem_or_slice",
                "count": len(times),
                "occurrence_count": len(times),
                "times": times,
                "clip": None,
                "in_scene": False,
                "trigger_labels": triggers,
                "occurrences": occs,
                "source_status": sfx_source_status,
                "rights_status": normalize_rights_status("unknown"),
                "evidence_origin": "tool_measured",
            })
    return motifs


def _derive_audio_source_status(entry: Any) -> str:
    """Derive honest source_status: never verified when sound_sources.*.source == 'unknown'."""
    if not isinstance(entry, dict):
        return normalize_source_status("unknown")
    raw_src = str(entry.get("source") or "unknown").strip().lower()
    if raw_src == "verified_metadata":
        return normalize_source_status("verified_metadata")
    if raw_src in ("", "unknown"):
        has_signal = bool(entry.get("leaning")) or bool(entry.get("probs"))
        return normalize_source_status("inferred_signal" if has_signal else "unknown")
    return normalize_source_status("inferred_signal")


def _derive_audio_rights_status(entry: Any) -> str:
    """Keep rights_status strictly 'unknown' unless explicitly verified."""
    if not isinstance(entry, dict):
        return normalize_rights_status("unknown")
    raw_src = str(entry.get("source") or "unknown").strip().lower()
    if raw_src in ("", "unknown"):
        return normalize_rights_status("unknown")
    explicit = entry.get("rights_status")
    if isinstance(explicit, str) and explicit.strip() in ("owned_original", "verified_cc0"):
        return normalize_rights_status(explicit)
    return normalize_rights_status("unknown")


def _extract_audio_tracks_and_provenance(
    rea_breakdown: dict[str, Any],
    *,
    media_id: str,
    run_dir: Path,
    duration_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stems = _as_dict(rea_breakdown.get("stems"))
    sound_sources = _as_dict(rea_breakdown.get("sound_sources"))
    level_db = _as_dict(stems.get("level_db"))

    bgm_file = _resolve_asset_file("audio_bgm.wav", run_dir) or _resolve_asset_file(stems.get("music"), run_dir)
    vocals_file = _resolve_asset_file(stems.get("vocals"), run_dir)
    effects_file = _resolve_asset_file(stems.get("effects"), run_dir)

    def _summarize_role(role_key: str) -> dict[str, Any]:
        entry = _as_dict(sound_sources.get(role_key))
        raw_probs = entry.get("probs")
        raw_ev = entry.get("evidence")
        raw_htc = entry.get("how_to_confirm")
        return {
            "source": str(entry.get("source") or "unknown"),
            "source_zh": entry.get("source_zh"),
            "leaning": entry.get("leaning"),
            "probs": dict(raw_probs) if isinstance(raw_probs, dict) else {},
            "evidence": list(raw_ev) if isinstance(raw_ev, list) else [],
            "how_to_confirm": list(raw_htc) if isinstance(raw_htc, list) else [],
            "source_status": _derive_audio_source_status(entry),
            "rights_status": _derive_audio_rights_status(entry),
        }

    music_prov = _summarize_role("music")
    voice_prov = _summarize_role("voice")
    sfx_prov = _summarize_role("sfx")

    audio_provenance: dict[str, Any] = {
        "format_context": dict(_as_dict(sound_sources.get("format_context"))),
        "music": music_prov,
        "voice": voice_prov,
        "sfx": sfx_prov,
        "summary_zh": sound_sources.get("summary_zh"),
        "stems_model": stems.get("model"),
        "effects_model": stems.get("effects_model"),
        "level_db": dict(level_db),
        "files": {
            "bgm": _rel_if_exists(bgm_file, run_dir),
            "vocals": _rel_if_exists(vocals_file, run_dir),
            "effects": _rel_if_exists(effects_file, run_dir),
        },
        "evidence_origin": "tool_measured",
    }

    tracks: list[dict[str, Any]] = []
    full_interval = make_interval(0.0, max(0.0, duration_s))
    role_specs: list[tuple[str, str, Path | None, dict[str, Any], Any]] = [
        ("vocals", "人声轨 (Vocals)", vocals_file, voice_prov, level_db.get("vocals")),
        ("music", "配乐轨 (BGM)", bgm_file, music_prov, level_db.get("music")),
        ("sfx", "音效轨 (SFX Stem)", effects_file, sfx_prov, level_db.get("effects")),
    ]

    idx_counter = 0
    for role_key, label_zh, file_path, prov, lvl in role_specs:
        has_any_info = (
            file_path is not None
            or prov["leaning"] is not None
            or bool(prov["probs"])
            or lvl is not None
        )
        if not has_any_info:
            continue
        idx_counter += 1
        tracks.append({
            "asset_id": scoped_id(media_id, "aud", idx_counter),
            "display_alias": f"AUD_{role_key.upper()}",
            "kind": "audio_track",
            "track_role": role_key,
            "kind_zh": label_zh,
            "representation": "audio_stem_or_slice",
            "file": _rel_if_exists(file_path, run_dir),
            "level_db": round(_safe_float(lvl, 0.0), 2) if lvl is not None else None,
            "interval": full_interval,
            "leaning": prov["leaning"],
            "probs": prov["probs"],
            "evidence": prov["evidence"],
            "how_to_confirm": prov["how_to_confirm"],
            "source_raw": prov["source"],
            "source_status": prov["source_status"],
            "rights_status": prov["rights_status"],
            "occurrence_count": 1,
            "occurrences": [{"interval": full_interval}],
            "evidence_origin": "tool_measured",
        })

    return tracks, audio_provenance


def _extract_item_interval_bounds(item: dict[str, Any]) -> tuple[float, float]:
    iv = item.get("interval")
    if isinstance(iv, dict) and iv.get("start_s") is not None:
        t0 = max(0.0, _safe_float(iv.get("start_s"), 0.0))
        t1 = max(t0, _safe_float(iv.get("end_s"), t0))
        return t0, t1
    raw_t0 = item.get("t0") if item.get("t0") is not None else item.get("start")
    raw_t1 = item.get("t1") if item.get("t1") is not None else item.get("end")
    t0 = max(0.0, _safe_float(raw_t0, 0.0))
    t1 = max(t0, _safe_float(raw_t1, t0))
    return t0, t1


def _norm_text_key(val: Any) -> str:
    return " ".join(str(val or "").strip().lower().split())


def _extract_anim_label(val: Any) -> str | None:
    if isinstance(val, dict):
        val = val.get("kind") or val.get("kind_zh")
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _is_classified_anim(val: Any) -> bool:
    lbl = _extract_anim_label(val)
    return lbl is not None and lbl.lower() != "unknown"


def _extract_text_style_assets(
    text_events: list[dict[str, Any]] | None,
    text_tracks: list[dict[str, Any]] | None,
    rea_breakdown: dict[str, Any],
    *,
    media_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events: list[dict[str, Any]] = [e for e in (text_events or []) if isinstance(e, dict)]
    tracks: list[dict[str, Any]] = [t for t in (text_tracks or []) if isinstance(t, dict)]

    if not events and text_events is None:
        pkg = rea_breakdown.get("packaging")
        raw_cues = pkg.get("text_cues") if isinstance(pkg, dict) else []
        if isinstance(raw_cues, list):
            events = [e for e in raw_cues if isinstance(e, dict)]

    # Index tracked animation results by id and by (round(t0, 2), text) so we enrich matching
    # events without dropping untracked OCR events (such as subtitles).
    track_by_id: dict[str, dict[str, Any]] = {}
    track_by_t0_t1_text: dict[tuple[float, float, str], dict[str, Any]] = {}
    track_by_t0_text: dict[tuple[float, str], dict[str, Any]] = {}
    tracks_by_text: dict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)

    method_from_tracks: str | None = None
    for tr in tracks:
        if method_from_tracks is None:
            raw_m = str(tr.get("method") or "").strip()
            if raw_m:
                method_from_tracks = raw_m
        tr_id = str(tr.get("id") or "").strip()
        if tr_id:
            track_by_id[tr_id] = tr
        tr_t0, tr_t1 = _extract_item_interval_bounds(tr)
        tr_txt = _norm_text_key(tr.get("text"))
        if tr_txt:
            track_by_t0_t1_text.setdefault((round(tr_t0, 2), round(tr_t1, 2), tr_txt), tr)
            track_by_t0_text.setdefault((round(tr_t0, 2), tr_txt), tr)
            tracks_by_text[tr_txt].append((tr_t0, tr))

    source_items: list[dict[str, Any]] = []
    if events:
        for ev in events:
            merged = dict(ev)
            ev_t0, ev_t1 = _extract_item_interval_bounds(ev)
            ev_txt = _norm_text_key(ev.get("text"))
            ev_id = str(ev.get("id") or ev.get("track_id") or "").strip()

            matched_tr: dict[str, Any] | None = None
            if ev_id and ev_id in track_by_id:
                matched_tr = track_by_id[ev_id]
            elif ev_txt:
                matched_tr = track_by_t0_t1_text.get((round(ev_t0, 2), round(ev_t1, 2), ev_txt))
                if matched_tr is None:
                    matched_tr = track_by_t0_text.get((round(ev_t0, 2), ev_txt))
                if matched_tr is None and ev_txt in tracks_by_text:
                    best_dt = 0.05 + 1e-9
                    for tr_t0, cand_tr in tracks_by_text[ev_txt]:
                        dt = abs(tr_t0 - ev_t0)
                        if dt <= best_dt:
                            best_dt = dt
                            matched_tr = cand_tr

            if matched_tr is not None:
                tr_ain = _extract_anim_label(matched_tr.get("anim_in"))
                tr_aout = _extract_anim_label(matched_tr.get("anim_out"))
                if tr_ain is not None and (tr_ain.lower() != "unknown" or merged.get("anim_in") is None):
                    merged["anim_in"] = tr_ain
                if tr_aout is not None and (tr_aout.lower() != "unknown" or merged.get("anim_out") is None):
                    merged["anim_out"] = tr_aout
                for prop_key in (
                    "fg_hex",
                    "bg_hex",
                    "contrast_ratio",
                    "enter_bounds",
                    "exit_bounds",
                    "enter_duration_ms",
                    "exit_duration_ms",
                    "confidence",
                    "status",
                    "method",
                ):
                    if matched_tr.get(prop_key) is not None:
                        merged[prop_key] = matched_tr[prop_key]
                merged["tracked"] = bool(matched_tr.get("tracked"))
                if "decoded" in matched_tr:
                    merged["decoded"] = bool(matched_tr.get("decoded"))
                if "classified" in matched_tr:
                    merged["classified"] = bool(matched_tr.get("classified"))
                if matched_tr.get("id"):
                    merged["track_id"] = matched_tr["id"]
                if merged.get("bbox") is None and matched_tr.get("bbox") is not None:
                    merged["bbox"] = matched_tr["bbox"]
            source_items.append(merged)
    else:
        source_items = [dict(tr) for tr in tracks]

    families: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    role_counts: Counter[str] = Counter()
    anim_in_counts: Counter[str] = Counter()
    anim_out_counts: Counter[str] = Counter()
    tracked_count = 0
    decoded_count = 0
    classified_count = 0

    for item in source_items:
        role = str(item.get("role") or item.get("kind_zh") or item.get("kind") or "text").strip()
        band = str(item.get("band") or "middle").strip()
        if not item.get("band") and isinstance(item.get("bbox"), (list, tuple)) and len(item["bbox"]) == 4:
            by = _safe_float(item["bbox"][1], 0.5)
            band = "top" if by < 0.28 else ("bottom" if by > 0.70 else "middle")
        role_counts[role] += 1
        families[(role, band)].append(item)

        if item.get("tracked") is True:
            tracked_count += 1
        if item.get("decoded") is True or item.get("tracked") is True:
            decoded_count += 1
        ain = _extract_anim_label(item.get("anim_in"))
        aout = _extract_anim_label(item.get("anim_out"))
        if _is_classified_anim(ain) or _is_classified_anim(aout):
            classified_count += 1
        if ain:
            anim_in_counts[ain] += 1
        if aout:
            anim_out_counts[aout] += 1

    style_assets: list[dict[str, Any]] = []
    sorted_fams = sorted(families.items(), key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1]))
    for idx, ((role, band), items) in enumerate(sorted_fams, start=1):
        colors: list[str] = []
        seen_c: set[str] = set()
        fonts_sizes: list[str] = []
        seen_fs: set[str] = set()
        samples: list[str] = []
        fam_anim_in: Counter[str] = Counter()
        fam_anim_out: Counter[str] = Counter()

        for it in items:
            for c_key in ("fg_hex", "bg_hex", "fill"):
                c_val = it.get(c_key)
                if isinstance(c_val, str) and c_val.strip() and c_val.strip() not in seen_c:
                    seen_c.add(c_val.strip())
                    colors.append(c_val.strip())
            style_obj = it.get("style")
            if isinstance(style_obj, dict):
                for c_key in ("fill", "fill_name"):
                    cv = style_obj.get(c_key)
                    if isinstance(cv, str) and cv.strip() and cv.strip() not in seen_c:
                        seen_c.add(cv.strip())
                        colors.append(cv.strip())
                if style_obj.get("font"):
                    fv = str(style_obj["font"]).strip()
                    if fv and fv not in seen_fs:
                        seen_fs.add(fv)
                        fonts_sizes.append(fv)
            sz = it.get("style_zh")
            if isinstance(sz, str) and sz.strip() and sz.strip() not in seen_fs:
                seen_fs.add(sz.strip())
                fonts_sizes.append(sz.strip())

            txt = str(it.get("text") or "").strip()
            if txt and len(samples) < 5 and txt not in samples:
                samples.append(_truncate(txt, 36))

            ain = _extract_anim_label(it.get("anim_in"))
            aout = _extract_anim_label(it.get("anim_out"))
            if ain:
                fam_anim_in[ain] += 1
            if aout:
                fam_anim_out[aout] += 1

        style_assets.append({
            "asset_id": scoped_id(media_id, "txtstyle", idx),
            "display_alias": f"TXT{idx:02d}",
            "kind": "text_style_asset",
            "representation": "text_overlay",
            "layer_role": role,
            "band": band,
            "sample_colors": colors[:8],
            "fonts_or_sizes": fonts_sizes[:6],
            "sample_texts": samples,
            "anim_in_counts": dict(fam_anim_in),
            "anim_out_counts": dict(fam_anim_out),
            "occurrence_count": len(items),
            "occurrences": [
                {
                    "text": _truncate(str(it.get("text") or ""), 48),
                    "interval": it.get("interval")
                    if isinstance(it.get("interval"), dict)
                    else make_interval(*_extract_item_interval_bounds(it)),
                }
                for it in items[:25]
            ],
            "source_status": normalize_source_status("inferred_signal"),
            "rights_status": normalize_rights_status("unknown"),
            "evidence_origin": "tool_measured",
        })

    total_text_events = len(source_items)
    resolved_method = (
        method_from_tracks
        or ("text_motion_tracks" if tracks else ("ocr_events_only" if events else "not_run"))
    )
    summary: dict[str, Any] = {
        "method": resolved_method,
        "total_text_events": total_text_events,
        "total_text_tracks": len(tracks),
        "decoded_count": decoded_count,
        "tracked_count": tracked_count,
        "classified_count": classified_count,
        "coverage": round(tracked_count / total_text_events, 4) if total_text_events > 0 else 0.0,
        "classified_coverage": round(classified_count / total_text_events, 4) if total_text_events > 0 else 0.0,
        "style_family_count": len(style_assets),
        "role_counts": dict(role_counts),
        "anim_in_counts": dict(anim_in_counts),
        "anim_out_counts": dict(anim_out_counts),
        "evidence_origin": "tool_measured",
    }
    return style_assets, summary


def render_unique_assets_sheet(
    *,
    run_dir: Path,
    output_dir: Path,
    template_clusters: list[dict[str, Any]],
    assets: list[dict[str, Any]],
    font_path: Path | None = None,
    max_items: int = 24,
    cols: int = 4,
) -> Path | None:
    """Render a dark-themed grid sheet of up to 24 deduplicated visual asset thumbnails."""
    candidates: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    seen_hashes: list[tuple[int, tuple[float, float, float], float]] = []

    def _try_add(image_rel: str | None, label: str, sublabel: str, accent: str) -> None:
        if len(candidates) >= max_items or not image_rel:
            return
        resolved = _resolve_asset_file(image_rel, run_dir)
        if resolved is None:
            return
        canon = resolved.resolve()
        if canon in seen_paths:
            return
        ph = compute_image_phash(canon)
        if ph is not None:
            bits, rgb, std = ph
            for prev_bits, prev_rgb, prev_std in seen_hashes:
                if hamming_distance(bits, prev_bits) <= 4:
                    if (
                        (std < _FLAT_STD_THRESHOLD or prev_std < _FLAT_STD_THRESHOLD)
                        and _rgb_distance(rgb, prev_rgb) > _FLAT_RGB_DIST_THRESHOLD
                    ):
                        continue
                    return
            seen_hashes.append(ph)
        seen_paths.add(canon)
        candidates.append({
            "path": canon,
            "label": label,
            "sublabel": sublabel,
            "accent": accent,
        })

    # Priority 1: Visual template exemplars (T1..Tk)
    for tpl in template_clusters:
        alias = str(tpl.get("display_alias") or "T?")
        cnt = _safe_int(tpl.get("occurrence_count"), 1)
        prod = str(tpl.get("production_label") or "")
        _try_add(tpl.get("exemplar_image"), f"{alias} ({cnt}镜)", prod, "#38bdf8")

    # Priority 2: Stickers
    for ast in assets:
        if ast.get("kind") == "sticker_overlay":
            alias = str(ast.get("display_alias") or "sticker")
            kzh = str(ast.get("kind_zh") or "贴纸")
            _try_add(ast.get("image"), alias, kzh, "#f59e0b")

    # Priority 3: Embedded assets
    for ast in assets:
        if ast.get("kind") == "embedded_asset":
            alias = str(ast.get("display_alias") or "EMB")
            kzh = str(ast.get("kind_zh") or "嵌入素材")
            sidx = ast.get("shot_index")
            _try_add(ast.get("image"), f"{alias} #{sidx}", kzh, "#10b981")

    # Priority 4: Top recurring motion elements & static graphics
    motion_and_static = [
        a for a in assets if a.get("kind") in ("motion_element", "static_graphic") and a.get("image")
    ]
    motion_and_static.sort(key=lambda a: (-_safe_int(a.get("occurrence_count"), 1), str(a.get("asset_id"))))
    for ast in motion_and_static:
        alias = str(ast.get("display_alias") or "EL")
        cnt = _safe_int(ast.get("occurrence_count"), 1)
        k_tag = "动效元素" if ast.get("kind") == "motion_element" else "静态图形"
        _try_add(ast.get("image"), f"{alias} (×{cnt})", k_tag, "#a855f7")

    # Priority 5: RGBA layer cutouts if slots remain
    for ast in assets:
        if ast.get("kind") == "rgba_layer_scene":
            alias = str(ast.get("display_alias") or "scene")
            _try_add(ast.get("layer_image") or ast.get("image"), alias, "估计前景抠图", "#ec4899")

    if not candidates:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "unique_assets_sheet.jpg"

    thumb_w, thumb_h = 280, 180
    meta_h = 56
    card_w = thumb_w + 16
    card_h = thumb_h + meta_h + 12
    pad = 16
    header_h = 74
    actual_cols = min(cols, len(candidates))
    rows = (len(candidates) + actual_cols - 1) // actual_cols

    canvas_w = max(680, pad + actual_cols * (card_w + pad))
    canvas_h = header_h + pad + rows * (card_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#0f172a")
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(font_path, 20)
    font_sub = load_font(font_path, 13)
    font_label = load_font(font_path, 14)
    font_small = load_font(font_path, 12)

    draw.text(
        (pad, 16),
        f"去重视觉素材总览 Unique Assets Sheet ({len(candidates)} 项 / {len(template_clusters)} 模板簇)",
        fill="#f8fafc",
        font=font_title,
    )
    draw.text(
        (pad, 46),
        "〔工具测量〕按视觉模板簇、贴纸叠加、嵌入素材与高频动效切片去重排布（版权状态默认未知，复用需另行确认）",
        fill="#94a3b8",
        font=font_sub,
    )

    for idx, cand in enumerate(candidates):
        r, c = divmod(idx, actual_cols)
        x0 = pad + c * (card_w + pad)
        y0 = header_h + pad + r * (card_h + pad)
        accent = cand["accent"]

        draw.rectangle([x0, y0, x0 + card_w, y0 + card_h], fill="#1e293b", outline="#334155", width=1)
        draw.rectangle([x0, y0, x0 + card_w, y0 + 4], fill=accent)

        box_x = x0 + 8
        box_y = y0 + 10
        draw.rectangle([box_x, box_y, box_x + thumb_w, box_y + thumb_h], fill="#0b1120")

        try:
            with Image.open(cand["path"]) as im:
                if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
                    bg = Image.new("RGBA", im.size, (15, 23, 42, 255))
                    rgba = im.convert("RGBA")
                    rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    rgb = im.convert("RGB")
                iw, ih = max(1, rgb.width), max(1, rgb.height)
                scale = min(thumb_w / iw, thumb_h / ih)
                nw = max(1, round(iw * scale))
                nh = max(1, round(ih * scale))
                resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                px = box_x + (thumb_w - nw) // 2
                py = box_y + (thumb_h - nh) // 2
                canvas.paste(resized, (px, py))
        except OSError:
            pass

        ty = box_y + thumb_h + 8
        draw.text((x0 + 10, ty), _truncate(cand["label"], 26), fill="#f8fafc", font=font_label)
        draw.text((x0 + 10, ty + 22), _truncate(cand["sublabel"], 30), fill="#94a3b8", font=font_small)

    canvas.save(out_path, format="JPEG", quality=92)
    return out_path


def build_assets_manifest(
    run_dir: Path,
    rea_breakdown: dict[str, Any],
    *,
    run_envelope: dict[str, Any],
    text_events: list[dict[str, Any]] | None = None,
    text_tracks: list[dict[str, Any]] | None = None,
    output_dir: Path | None = None,
    font_path: Path | None = None,
) -> dict[str, Any]:
    """Build the canonical v2.0 Asset BOM, visual template clusters, provenance audit, and contact sheet."""
    run_dir = Path(run_dir)
    bd = rea_breakdown if isinstance(rea_breakdown, dict) else {}
    env = run_envelope if isinstance(run_envelope, dict) else {}

    media_id = str(
        env.get("media_id")
        or make_media_id(str(env.get("sha256") or env.get("run_id") or run_dir.name))
    )
    duration_s = _safe_float(env.get("duration_s"), 0.0)
    shots = [s for s in (bd.get("shots") or []) if isinstance(s, dict)]
    if duration_s <= 0.0 and shots:
        duration_s = max(_safe_float(s.get("end"), 0.0) for s in shots)

    scenes_list, scenes_file_found = _load_scenes_json(run_dir)
    scenes_by_shot: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for sc in scenes_list:
        s_idx = _safe_int(sc.get("shot"), 0)
        if s_idx > 0:
            scenes_by_shot[s_idx].append(sc)

    template_clusters = cluster_visual_templates(
        shots,
        media_id=media_id,
        run_dir=run_dir,
        scenes_by_shot=scenes_by_shot,
    )

    embedded_assets = _extract_embedded_assets(shots, media_id=media_id, run_dir=run_dir)
    sticker_assets = _extract_sticker_overlays(bd, media_id=media_id, run_dir=run_dir, duration_s=duration_s)
    motion_static_assets, phash_dedup_saved = _extract_motion_and_static_assets(
        shots,
        media_id=media_id,
        run_dir=run_dir,
    )
    rgba_scene_assets = _extract_rgba_layer_scenes(scenes_list, media_id=media_id, run_dir=run_dir)
    sfx_motifs = _extract_sfx_motifs(bd, media_id=media_id, run_dir=run_dir)
    audio_tracks, audio_provenance = _extract_audio_tracks_and_provenance(
        bd,
        media_id=media_id,
        run_dir=run_dir,
        duration_s=duration_s,
    )
    text_style_assets, text_motion_summary = _extract_text_style_assets(
        text_events,
        text_tracks,
        bd,
        media_id=media_id,
    )

    all_assets: list[dict[str, Any]] = [
        *embedded_assets,
        *sticker_assets,
        *motion_static_assets,
        *rgba_scene_assets,
        *sfx_motifs,
        *audio_tracks,
        *text_style_assets,
    ]

    counts_by_kind = dict(Counter(str(a.get("kind") or "unknown") for a in all_assets))
    unique_visual_crops = sum(
        1
        for a in all_assets
        if a.get("kind") in ("sticker_overlay", "embedded_asset", "motion_element", "static_graphic", "rgba_layer_scene")
        and a.get("image")
    )

    video_ctx = _as_dict(bd.get("video_context"))
    transcoded = bool(video_ctx.get("transcoded"))
    raw_platforms = video_ctx.get("platform")
    platforms = [str(p) for p in raw_platforms if p] if isinstance(raw_platforms, list) else []
    transcode_warning: str | None = None
    if transcoded:
        plat_txt = f" ({', '.join(platforms)})" if platforms else ""
        transcode_warning = (
            f"〔工具测量〕检测到二次转码特征{plat_txt}：画面颗粒、压缩痕迹与部分编码器元数据可能反映平台重编码而非原始工程。"
        )

    provenance = _as_dict(bd.get("provenance"))
    audit_notes: list[str] = []
    if transcode_warning:
        audit_notes.append(transcode_warning)
    encoder = str(provenance.get("encoder") or "").strip()
    container = str(provenance.get("container") or "").strip()
    if encoder or container:
        audit_notes.append(
            f"〔工具测量〕容器/编码器元数据: container={container or 'unknown'}, encoder={encoder or 'unknown'}。"
        )
    if provenance.get("aigc"):
        audit_notes.append(f"〔工具测量〕元数据检测到 AIGC 标识: {provenance.get('aigc')}。")
    if audio_provenance["music"]["source"] == "unknown":
        audit_notes.append(
            "〔工具测量〕配乐来源未验证 (source=unknown)：当前倾向仅为启发式信号，rights_status 保持 unknown，商用/复用前需人工核验。"
        )
    if audio_provenance["voice"]["source"] == "unknown":
        audit_notes.append(
            "〔工具测量〕人声来源未验证 (source=unknown)：TTS 与真人录音尚需人工听辨核实，rights_status 保持 unknown。"
        )
    if not scenes_file_found:
        audit_notes.append("〔工具测量〕未发现 rea/frames/scenes.json，跳过估计前景 RGBA 图层清单提取。")

    sheet_rel: str | None = None
    if output_dir is not None:
        sheet_path = render_unique_assets_sheet(
            run_dir=run_dir,
            output_dir=Path(output_dir),
            template_clusters=template_clusters,
            assets=all_assets,
            font_path=font_path,
        )
        if sheet_path is not None:
            sheet_rel = relative_posix(sheet_path, run_dir)

    run_summary: dict[str, Any] = {
        "run_id": env.get("run_id") or run_dir.name,
        "media_id": media_id,
        "mode": env.get("mode") or "video",
        "title": env.get("title") or "",
        "duration_s": round(duration_s, 3),
        "fps": _safe_float(env.get("fps"), _safe_float(video_ctx.get("fps"), 30.0)),
        "resolution": env.get("resolution") or {"width": 0, "height": 0},
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "run": run_summary,
        "summary": {
            "total_assets": len(all_assets),
            "counts_by_kind": counts_by_kind,
            "template_count": len(template_clusters),
            "unique_visual_crop_count": unique_visual_crops,
            "phash_dedup_saved": phash_dedup_saved,
            "transcoded": transcoded,
            "transcode_warning": transcode_warning,
            "evidence_origin": "tool_measured",
        },
        "template_clusters": template_clusters,
        "assets": all_assets,
        "audio_provenance": audio_provenance,
        "sfx_motifs": sfx_motifs,
        "text_motion_summary": text_motion_summary,
        "unique_assets_sheet": sheet_rel,
        "provenance_audit_notes": audit_notes,
    }
