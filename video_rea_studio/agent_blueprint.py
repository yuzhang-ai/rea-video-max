"""Progressive-disclosure engineering blueprint (`agent/`) and one-pass review round-trip (`apply_v2_review`).

Generates maximally detailed, machine-actionable engineering files for Stage-2 production Agents:
- `agent/INDEX.md` (YAML frontmatter + progressive-disclosure token map + Stage-2 handoff + uncertainties)
- `agent/assets_manifest.json` & `agent/01_assets_and_provenance.md`
- `agent/performance_timeline.json` & `agent/02_performance_motion_rhythm.md`
- `agent/structure_blueprint.json` & `agent/03_structure_hook_twist_ending.md`
- `agent/review_contract.json`
- `agent/shots/shot_001.json` .. `shot_NNN.json`

Strictly tags `〔工具测量〕` vs `〔Agent 判断〕` and enforces evidence_ids validation on review merge.
"""

from __future__ import annotations

import json
import math
import shutil
import statistics
from pathlib import Path
from typing import Any

from video_rea_studio.human_atlas import render_human_atlas
from video_rea_studio.rhythm_engine import format_mmss
from video_rea_studio.v2_schema import (
    SCHEMA_VERSION,
    make_interval,
    make_media_id,
    normalize_rights_status,
    normalize_source_status,
    relative_posix,
    scoped_id,
    utc_now_iso,
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _as_dict(raw: Any) -> dict[str, Any]:
    return raw if isinstance(raw, dict) else {}


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _safe_opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _esc(val: Any) -> str:
    if val is None or val == "":
        return "-"
    return str(val).replace("|", "\\|").replace("\n", " ").strip()


def _estimate_tokens(text: str) -> int:
    """Deterministic UTF-8 byte-based token estimate (~3.2 bytes/token for mixed CJK/EN/JSON)."""
    return max(1, round(len(text.encode("utf-8")) / 3.2))


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _format_label(raw: Any) -> str:
    if isinstance(raw, dict):
        return str(raw.get("label_zh") or raw.get("label") or raw.get("name") or "").strip()
    return str(raw or "").strip()


def _format_palette(raw: Any) -> str:
    if not isinstance(raw, list) or not raw:
        return "-"
    hexes: list[str] = []
    for item in raw[:5]:
        if isinstance(item, str) and item.strip():
            hexes.append(item.strip())
        elif isinstance(item, dict):
            hx = str(item.get("hex") or item.get("color") or "").strip()
            if hx:
                hexes.append(hx)
    return ", ".join(f"`{h}`" for h in hexes) if hexes else "-"


def _format_recreation_refs(raw: Any) -> str:
    if isinstance(raw, dict):
        parts_d: list[str] = []
        if raw.get("note"):
            parts_d.append(str(raw["note"]))
        route = raw.get("route")
        if isinstance(route, list) and route:
            parts_d.append(" / ".join(str(x) for x in route[:3] if x))
        elif isinstance(route, str) and route.strip():
            parts_d.append(route.strip())
        if raw.get("rule"):
            parts_d.append(str(raw["rule"]))
        return "；".join(parts_d) if parts_d else "-"
    if not isinstance(raw, list) or not raw:
        return "-"
    parts: list[str] = []
    for item in raw[:3]:
        if isinstance(item, dict):
            txt = str(item.get("route") or item.get("note") or item.get("method") or json.dumps(item, ensure_ascii=False))
            parts.append(txt)
        elif item:
            parts.append(str(item))
    return "；".join(parts) if parts else "-"


def _normalize_av_list(raw: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if isinstance(raw, list):
        items = [x for x in raw if isinstance(x, dict)]
    elif isinstance(raw, dict):
        pairs = raw.get("pairs")
        if isinstance(pairs, list):
            items = [x for x in pairs if isinstance(x, dict)]
        elif isinstance(pairs, dict):
            for k, v in pairs.items():
                if isinstance(v, dict):
                    row = dict(v)
                    row.setdefault("pair", str(k))
                    items.append(row)
        elif isinstance(raw.get("associations"), list):
            items = [x for x in raw["associations"] if isinstance(x, dict)]
        else:
            for k, v in raw.items():
                if isinstance(v, dict) and ("measured_rate" in v or "excess_pct" in v or "z_score" in v):
                    row = dict(v)
                    row.setdefault("pair", str(k))
                    items.append(row)
    return items


def _extract_agent_judgment(structure_blueprint: dict[str, Any]) -> dict[str, Any]:
    """Read unified Agent judgments from nested `agent_judgment` or top-level `structure_engine` keys."""
    aj = _as_dict(structure_blueprint.get("agent_judgment"))
    raw_skel = aj.get("structure_skeleton") or structure_blueprint.get("structure_skeleton")
    skel_str = str(raw_skel.get("value") if isinstance(raw_skel, dict) else (raw_skel or "")).strip()
    segments = list(aj.get("segments") or structure_blueprint.get("segments") or [])
    rehooks = list(aj.get("rehooks") or structure_blueprint.get("rehooks") or [])
    rr = _as_dict(aj.get("rhythm_rules") or structure_blueprint.get("rhythm_rules"))
    pn = _as_dict(aj.get("production_notes") or structure_blueprint.get("production_notes"))
    hook_r = _as_dict(
        aj.get("hook_review") or _as_dict(structure_blueprint.get("opening_hook")).get("agent_judgment")
    )
    end_r = _as_dict(
        aj.get("ending_review") or _as_dict(structure_blueprint.get("ending_forensics")).get("agent_judgment")
    )
    effect_lib = list(aj.get("effect_library") or pn.get("effect_library_entries") or [])
    reviewed = bool(
        aj.get("review_applied")
        or segments
        or rehooks
        or skel_str
        or hook_r.get("reviewed")
        or end_r.get("reviewed")
        or rr.get("reviewed")
    )
    return {
        "review_applied": reviewed,
        "structure_skeleton": skel_str,
        "segments": segments,
        "rehooks": rehooks,
        "rhythm_rules": rr,
        "production_notes": pn,
        "hook_review": hook_r,
        "ending_review": end_r,
        "effect_library": effect_lib,
    }


def _format_track_summary(raw: Any) -> str:
    if isinstance(raw, str):
        return _esc(raw)
    if isinstance(raw, dict):
        parts: list[str] = []
        for k, v in raw.items():
            if k in ("source", "evidence_ids", "opening_line_snippets_0_15s", "first_sentence"):
                continue
            if v is not None and v != "" and v != []:
                parts.append(f"{k}={v}")
            if len(parts) >= 6:
                break
        return _esc("；".join(parts) if parts else "-")
    return _esc(raw)


def _shot_interval(shot: dict[str, Any]) -> dict[str, Any]:
    iv = shot.get("interval")
    if isinstance(iv, dict) and "start_s" in iv and "end_s" in iv:
        return make_interval(_safe_float(iv.get("start_s")), _safe_float(iv.get("end_s")))
    s0 = _safe_float(shot.get("start_s") if shot.get("start_s") is not None else shot.get("start"), 0.0)
    s1 = _safe_float(
        shot.get("end_s") if shot.get("end_s") is not None else shot.get("end"),
        s0 + _safe_float(shot.get("duration") or shot.get("duration_s"), 0.0),
    )
    return make_interval(s0, max(s0, s1))


def _intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    if b1 <= b0:
        return a0 <= b0 < a1 or (a1 == a0 and abs(b0 - a0) <= 0.05)
    return max(a0, b0) < min(a1, b1)


def _resolve_rel_path(raw_path: Any, *, base_dir: Path, source_run_dir: Path | None) -> str | None:
    if not raw_path:
        return None
    p = Path(str(raw_path))
    if p.is_absolute():
        return relative_posix(p, base_dir)
    if source_run_dir is not None:
        cand = source_run_dir / p
        if cand.exists():
            return relative_posix(cand, base_dir)
        rea_cand = source_run_dir / "rea" / p
        if rea_cand.exists():
            return relative_posix(rea_cand, base_dir)
    return p.as_posix()


def _detect_visual_sheets(
    out_dir: Path,
    assets_manifest: dict[str, Any],
    source_run_dir: Path | None,
) -> dict[str, str | None]:
    unique_sheet = _resolve_rel_path(
        assets_manifest.get("unique_assets_sheet"),
        base_dir=out_dir,
        source_run_dir=source_run_dir,
    )
    if unique_sheet is None:
        for cand in (
            out_dir / "unique_assets_sheet.jpg",
            out_dir / "agent" / "unique_assets_sheet.jpg",
            (source_run_dir / "unique_assets_sheet.jpg") if source_run_dir else None,
            (source_run_dir / "artifacts" / "unique_assets_sheet.jpg") if source_run_dir else None,
        ):
            if cand is not None and cand.is_file():
                unique_sheet = relative_posix(cand, out_dir)
                break

    storyboard: str | None = None
    for cand in (
        out_dir / "storyboard_clean.jpg",
        out_dir / "artifacts" / "storyboard_clean.jpg",
        (source_run_dir / "storyboard_clean.jpg") if source_run_dir else None,
        (source_run_dir / "artifacts" / "storyboard_clean.jpg") if source_run_dir else None,
    ):
        if cand is not None and cand.is_file():
            storyboard = relative_posix(cand, out_dir)
            break

    return {
        "unique_assets_sheet": unique_sheet,
        "storyboard_clean": storyboard,
    }


def _collect_text_cues(
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    rea_breakdown: dict[str, Any],
) -> list[dict[str, Any]]:
    cues: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()
    sources: list[Any] = [
        (performance_timeline.get("text_motion_summary") or {}).get("tracks"),
        (performance_timeline.get("text_motion_summary") or {}).get("cues"),
        (assets_manifest.get("text_motion_summary") or {}).get("tracks"),
        (assets_manifest.get("text_motion_summary") or {}).get("cues"),
        (rea_breakdown.get("packaging") or {}).get("text_cues"),
    ]
    for src in sources:
        if not isinstance(src, list):
            continue
        for item in src:
            if not isinstance(item, dict):
                continue
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            iv = _as_dict(item.get("interval"))
            t0 = _safe_float(
                item.get("t0")
                if item.get("t0") is not None
                else (iv.get("start_s") if iv.get("start_s") is not None else item.get("start")),
                0.0,
            )
            t1 = _safe_float(
                item.get("t1")
                if item.get("t1") is not None
                else (iv.get("end_s") if iv.get("end_s") is not None else item.get("end")),
                t0 + 0.1,
            )
            key = (txt.lower(), round(t0, 1))
            if key in seen:
                continue
            seen.add(key)
            cues.append({
                "text": txt,
                "t0": round(t0, 3),
                "t1": round(max(t0, t1), 3),
                "kind": str(item.get("kind_zh") or item.get("kind") or "text"),
                "band": str(item.get("band") or "middle"),
                "anim_in": item.get("anim_in"),
                "anim_out": item.get("anim_out"),
                "fill": item.get("fill") or item.get("color"),
            })
    cues.sort(key=lambda c: c["t0"])
    return cues


def _collect_sfx_events(
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    rea_breakdown: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[float, str]] = set()
    # From sfx_motifs
    for motif in assets_manifest.get("sfx_motifs") or []:
        if not isinstance(motif, dict):
            continue
        mid = str(motif.get("motif_id") or motif.get("asset_id") or motif.get("id") or "")
        lbl = str(motif.get("label") or motif.get("type") or "sfx")
        for ts in motif.get("timestamps") or motif.get("occurrences") or []:
            t_val = _safe_float(ts.get("t") if isinstance(ts, dict) else ts, -1.0)
            if t_val < 0.0:
                continue
            key = (round(t_val, 2), mid or lbl)
            if key not in seen:
                seen.add(key)
                out.append({"t_s": round(t_val, 3), "motif_id": mid, "type": lbl})
    # From rhythm_tracks_v2 and rea_breakdown
    sfx_node = (rea_breakdown.get("audio") or {}).get("sfx")
    rea_sfx_list = sfx_node.get("events") if isinstance(sfx_node, dict) else (sfx_node if isinstance(sfx_node, list) else [])
    raw_lists = [
        (performance_timeline.get("rhythm_tracks_v2") or {}).get("sfx_events"),
        rea_sfx_list,
    ]
    for src in raw_lists:
        if not isinstance(src, list):
            continue
        for ev in src:
            if isinstance(ev, (int, float)):
                t_val = _safe_float(ev, -1.0)
                if t_val >= 0.0 and not any(abs(x["t_s"] - t_val) <= 0.05 for x in out):
                    out.append({"t_s": round(t_val, 3), "motif_id": "", "type": "sfx"})
            elif isinstance(ev, dict):
                t_val = _safe_float(ev.get("t") if ev.get("t") is not None else ev.get("t_s"), -1.0)
                if t_val >= 0.0 and not any(abs(x["t_s"] - t_val) <= 0.05 for x in out):
                    out.append({
                        "t_s": round(t_val, 3),
                        "motif_id": str(ev.get("motif_id") or ev.get("group") or ""),
                        "type": str(ev.get("type") or "sfx"),
                        "sync_with_visual": bool(ev.get("sync_with_visual")),
                    })
    out.sort(key=lambda e: e["t_s"])
    return out


# ---------------------------------------------------------------------------
# Per-Shot Engineering Cards Builder (`agent/shots/shot_NNN.json`)
# ---------------------------------------------------------------------------
def _build_shot_cards(
    *,
    out_dir: Path,
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
    rea_breakdown: dict[str, Any],
    source_run_dir: Path | None,
    preserved_cards: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    media_id = str(run_envelope.get("media_id") or make_media_id(str(run_envelope.get("run_id") or "run")))
    raw_perfs = list(performance_timeline.get("shot_performances") or [])
    rea_shots = list(rea_breakdown.get("shots") or [])
    rea_by_idx: dict[int, dict[str, Any]] = {}
    for idx, rs in enumerate(rea_shots, start=1):
        if isinstance(rs, dict):
            rea_by_idx[int(_safe_float(rs.get("index"), idx))] = rs

    # Fallback to rea_breakdown shots when performance_timeline has no shot_performances
    source_shots: list[dict[str, Any]] = raw_perfs if raw_perfs else rea_shots

    templates = [t for t in (assets_manifest.get("template_clusters") or []) if isinstance(t, dict)]
    assets_list = [a for a in (assets_manifest.get("assets") or []) if isinstance(a, dict)]
    text_cues = _collect_text_cues(assets_manifest, performance_timeline, rea_breakdown)
    sfx_events = _collect_sfx_events(assets_manifest, performance_timeline, rea_breakdown)
    asr_lines = [ln for ln in (structure_blueprint.get("timeline_context") or []) if isinstance(ln, dict)]
    peaks = [p for p in (structure_blueprint.get("highlight_peaks") or []) if isinstance(p, dict)]

    # Build template membership lookup (accepting both scoped and raw shot IDs)
    shot_to_tpl: dict[str, dict[str, Any]] = {}
    for tpl in templates:
        for sid in tpl.get("member_shot_ids") or []:
            shot_to_tpl[str(sid)] = tpl

    cards: list[dict[str, Any]] = []
    for pos, sh in enumerate(source_shots, start=1):
        if not isinstance(sh, dict):
            continue
        idx = int(_safe_float(sh.get("index"), pos))
        raw_sid = str(sh.get("shot_id") or sh.get("id") or f"shot_{idx:03d}")
        canon_sid = raw_sid if ":" in raw_sid else scoped_id(media_id, "shot", idx)
        iv = _shot_interval(sh)
        s0, s1 = float(iv["start_s"]), float(iv["end_s"])
        rea_sh = rea_by_idx.get(idx, {})
        prev_card = (preserved_cards or {}).get(idx, {})

        # Match template
        matched_tpl: dict[str, Any] | None = (
            shot_to_tpl.get(canon_sid) or shot_to_tpl.get(raw_sid) or shot_to_tpl.get(f"shot_{idx:03d}")
        )
        tpl_id = str(matched_tpl.get("asset_id") or matched_tpl.get("id") or "") if matched_tpl else None
        tpl_alias = str(matched_tpl.get("display_alias") or "") if matched_tpl else None

        # Match overlapping assets
        linked_assets: list[dict[str, Any]] = []
        for asset in assets_list:
            aid = str(asset.get("asset_id") or asset.get("id") or "")
            occs = asset.get("occurrences") or []
            matched = False
            if isinstance(occs, list):
                for occ in occs:
                    if isinstance(occ, str) and occ in (canon_sid, raw_sid, f"shot_{idx:03d}"):
                        matched = True
                        break
                    if isinstance(occ, dict):
                        o_sid = str(occ.get("shot_id") or "")
                        if o_sid and o_sid in (canon_sid, raw_sid, f"shot_{idx:03d}"):
                            matched = True
                            break
                        ot0 = _safe_opt_float(occ.get("start_s") if occ.get("start_s") is not None else occ.get("t"))
                        ot1 = _safe_opt_float(occ.get("end_s"))
                        if ot0 is not None and _intervals_overlap(s0, s1, ot0, ot1 if ot1 is not None else ot0):
                            matched = True
                            break
            if matched:
                linked_assets.append({
                    "asset_id": aid,
                    "display_alias": str(asset.get("display_alias") or aid),
                    "kind": str(asset.get("kind") or ""),
                    "representation": str(asset.get("representation") or ""),
                    "source_status": normalize_source_status(asset.get("source_status")),
                    "rights_status": normalize_rights_status(asset.get("rights_status")),
                })

        # Overlapping burst-tracked text cues
        ov_text = [c for c in text_cues if _intervals_overlap(s0, s1, c["t0"], c["t1"])]
        if not ov_text and prev_card.get("overlapping_text_cues"):
            ov_text = list(prev_card["overlapping_text_cues"])

        # Overlapping SFX (strict half-open [start_s, end_s), inclusive end only on final shot)
        is_last_shot = pos == len(source_shots)
        ov_sfx = [
            e
            for e in sfx_events
            if ((s0 <= e["t_s"] <= s1) if is_last_shot else (s0 <= e["t_s"] < s1))
        ]

        # Overlapping enriched ASR lines
        ov_asr: list[dict[str, Any]] = []
        for ln in asr_lines:
            l_iv = _as_dict(ln.get("interval"))
            l0 = _safe_float(
                ln.get("start_s") if ln.get("start_s") is not None else l_iv.get("start_s", ln.get("start")),
                0.0,
            )
            l1 = _safe_float(
                ln.get("end_s") if ln.get("end_s") is not None else l_iv.get("end_s", ln.get("end")),
                l0,
            )
            if _intervals_overlap(s0, s1, l0, l1):
                ov_asr.append({
                    "line_id": ln.get("line_id"),
                    "t": str(ln.get("t") or format_mmss(l0)),
                    "start_s": round(l0, 3),
                    "end_s": round(l1, 3),
                    "text": str(ln.get("text") or ""),
                    "rate": ln.get("rate"),
                    "pause_s": ln.get("pause_s"),
                })

        # Relative media refs (preserving existing refs during apply_v2_review)
        rea_assets = _as_dict(rea_sh.get("assets"))
        prev_refs = _as_dict(prev_card.get("media_refs"))
        media_refs: dict[str, str | None] = {
            "steady_frame": _resolve_rel_path(rea_assets.get("steady_frame"), base_dir=out_dir, source_run_dir=source_run_dir)
            or prev_refs.get("steady_frame"),
            "first_frame": _resolve_rel_path(rea_assets.get("first_frame"), base_dir=out_dir, source_run_dir=source_run_dir)
            or prev_refs.get("first_frame"),
            "mid_frame": _resolve_rel_path(rea_assets.get("mid_frame"), base_dir=out_dir, source_run_dir=source_run_dir)
            or prev_refs.get("mid_frame"),
            "last_frame": _resolve_rel_path(rea_assets.get("last_frame"), base_dir=out_dir, source_run_dir=source_run_dir)
            or prev_refs.get("last_frame"),
            "strip": _resolve_rel_path(rea_assets.get("strip"), base_dir=out_dir, source_run_dir=source_run_dir)
            or prev_refs.get("strip"),
            "template_exemplar": _resolve_rel_path(
                matched_tpl.get("exemplar_image") if matched_tpl else None,
                base_dir=out_dir,
                source_run_dir=source_run_dir,
            )
            or prev_refs.get("template_exemplar"),
        }
        media_refs["preferred_frame"] = _select_preferred_frame_ref(media_refs)
        sample_triplets = _compute_sample_triplets_sec(s0, s1)

        # Normalize transition_in
        tr_raw = sh.get("transition_in")
        if isinstance(tr_raw, dict):
            tr_obj = dict(tr_raw)
            tr_obj.setdefault("type", "cut")
        else:
            tr_obj = {"type": str(tr_raw or ("start" if idx == 1 else "cut")), "start_s": s0, "end_s": s0, "duration_s": 0.0, "score": None}

        # Collect canonical evidence_ids linked to this shot
        ev_ids: list[str] = [canon_sid]
        if tpl_id:
            ev_ids.append(tpl_id)
        for la in linked_assets:
            if la["asset_id"] and la["asset_id"] not in ev_ids:
                ev_ids.append(la["asset_id"])
        for pk in peaks:
            pt = _safe_float(pk.get("t") if pk.get("t") is not None else pk.get("t_s"), -1.0)
            pid = str(pk.get("event_id") or pk.get("peak_id") or pk.get("id") or "")
            if pid and s0 <= pt <= s1 and pid not in ev_ids:
                ev_ids.append(pid)

        prod_src = str(sh.get("production_source") or "tool_measured")
        cards.append({
            "schema_version": SCHEMA_VERSION,
            "media_id": media_id,
            "shot_id": canon_sid,
            "raw_shot_id": raw_sid,
            "index": idx,
            "interval": iv,
            "frame_range": sh.get("frame_range") or rea_sh.get("frame_range"),
            "production_label": _format_label(sh.get("production_label") or rea_sh.get("production_label")),
            "production_source": prod_src,
            "signal_production_label": _format_label(sh.get("signal_production_label") or sh.get("production_label")),
            "confidence": round(_safe_float(sh.get("confidence"), 0.0), 3),
            "shot_size": sh.get("shot_size"),
            "narrative_function_tag": sh.get("narrative_function_tag"),
            "review_notes": sh.get("review_notes"),
            "transition_in": tr_obj,
            "camera_motion": sh.get("camera_motion") or {},
            "visual_craft": sh.get("visual_craft") or {},
            "motion_events": list(sh.get("motion_events") or []),
            "overlapping_text_cues": ov_text,
            "overlapping_sfx": ov_sfx,
            "linked_template_id": tpl_id,
            "linked_template_alias": tpl_alias,
            "linked_assets": linked_assets,
            "overlapping_asr_lines": ov_asr,
            "sample_triplets_sec": sample_triplets,
            "media_refs": media_refs,
            "evidence_ids": ev_ids,
        })

    cards.sort(key=lambda c: c["index"])
    return cards


# ---------------------------------------------------------------------------
# Markdown Generators (01, 02, 03, INDEX)
# ---------------------------------------------------------------------------
def _render_01_assets_md(
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    visual_sheets: dict[str, str | None],
) -> str:
    media_id = str(run_envelope.get("media_id") or "")
    title = str(run_envelope.get("title") or run_envelope.get("run_id") or "参考视频")
    summary = assets_manifest.get("summary") or {}
    templates = [t for t in (assets_manifest.get("template_clusters") or []) if isinstance(t, dict)]
    assets = [a for a in (assets_manifest.get("assets") or []) if isinstance(a, dict)]
    audio_prov = assets_manifest.get("audio_provenance") or {}
    sfx_motifs = [s for s in (assets_manifest.get("sfx_motifs") or []) if isinstance(s, dict)]
    tm = assets_manifest.get("text_motion_summary") or {}
    review_applied = bool(assets_manifest.get("review_applied"))

    lines: list[str] = [
        f"# 01 · 视觉资产、模板与来源版权审计｜{title}",
        "",
        f"> **Schema**: `{SCHEMA_VERSION}` | **Media ID**: `{media_id}` | **复核状态**: {'已应用 Agent 复核' if review_applied else '仅工具测量（待复核）'}",
        f"> **资产图谱引用**: `unique_assets_sheet={visual_sheets.get('unique_assets_sheet') or '未生成'}` | `storyboard_clean={visual_sheets.get('storyboard_clean') or '未生成'}`",
        "> **口径红线**: 严格区分 `〔工具测量〕` 与 `〔Agent 判断〕`；来源/版权未核实一律诚实标注 `unknown`，严禁假定已清权。",
        "",
        "## 1.1 资产清单总览 BOM〔工具测量〕",
        "",
        "| 资产维度 | 数量〔工具测量〕 | 说明 |",
        "| --- | ---: | --- |",
        f"| 视觉模板簇 (Template Clusters) | {summary.get('template_count', len(templates))} | 跨镜头复用的主视觉版式 `T1..Tk` |",
        f"| 结构化资产条目 (Total Assets) | {summary.get('total_assets', len(assets))} | 嵌入原件 / 贴纸 HUD / 去重动效 / RGBA 分层 |",
        f"| 音效母题 (SFX Motifs) | {summary.get('sfx_motif_count', len(sfx_motifs))} | 聚类后的可复用音效母题 `F1..Fn` |",
        f"| 追踪文字动效轨 (Tracked Text) | {tm.get('total_tracks', tm.get('total_cues', 0))} | Burst 追踪去重后的入出场花字/标注 |",
        "",
        "## 1.2 视觉模板簇（Template Clusters `T1..Tk`）",
        "",
    ]
    if templates:
        lines.extend([
            "| Asset ID | 别名/用途 | 出现次数〔工具测量〕 | 累计时长〔工具测量〕 | 制作类别 | 主色板〔工具测量〕 | 成员镜头 (`evidence_ids`) | 样本图 | 来源状态 | 版权状态 | 复刻/替代路径 |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for idx, tpl in enumerate(templates, start=1):
            aid = str(tpl.get("asset_id") or tpl.get("id") or f"T{idx}")
            tag = "〔Agent 判断〕" if tpl.get("review_source") == "agent_judgment" else "〔工具测量〕"
            alias = f"{_esc(tpl.get('display_alias') or aid)} {tag}"
            occ = int(_safe_float(tpl.get("occurrence_count"), len(tpl.get("member_shot_ids") or [])))
            dur_s = round(_safe_float(tpl.get("total_duration_s") or tpl.get("duration_s"), 0.0), 1)
            plbl = _esc(_format_label(tpl.get("production_label")))
            pal = _format_palette(tpl.get("dominant_palette"))
            mems = [str(m) for m in (tpl.get("member_shot_ids") or [])]
            mem_str = ", ".join(f"`{m}`" for m in mems[:6]) + (f" (+{len(mems) - 6})" if len(mems) > 6 else "")
            ex_img = f"`{tpl['exemplar_image']}`" if tpl.get("exemplar_image") else "-"
            src_st = normalize_source_status(tpl.get("source_status"))
            rts_st = normalize_rights_status(tpl.get("rights_status"))
            refs = _esc(_format_recreation_refs(tpl.get("recreation_refs")))
            lines.append(
                f"| `{_esc(aid)}` | {alias} | {occ} | {dur_s}s | {plbl} | {pal} | {mem_str or '-'} | {ex_img} | `{src_st}` | `{rts_st}` | {refs} |"
            )
    else:
        lines.append("> 〔工具测量〕未检出重复视觉模板簇。")

    # Categorized Assets (Embedded, Stickers/HUDs, Motion Elements, RGBA Layers, Other)
    lines.extend(["", "## 1.3 细分视觉资产清单（嵌入原件 / 贴纸HUD / 去重动效 / RGBA分层）", ""])
    if assets:
        groups: list[tuple[str, list[dict[str, Any]]]] = [
            ("嵌入原件 (Embedded Originals)", []),
            ("贴纸与 HUD 覆盖层 (Stickers & HUDs)", []),
            ("去重动效元素与裁剪块 (Motion Elements & Flattened Crops)", []),
            ("RGBA 分层场景 (Alpha Layer Cutouts)", []),
            ("其他资产 (Other Assets)", []),
        ]
        for a in assets:
            kind = str(a.get("kind") or "").lower()
            rep = str(a.get("representation") or "").lower()
            if rep == "embedded_original" or kind == "embedded":
                groups[0][1].append(a)
            elif kind in ("sticker", "hud", "overlay", "badge", "icon", "ui"):
                groups[1][1].append(a)
            elif rep == "estimated_alpha_cutout" or "rgba" in kind or "layer" in kind:
                groups[3][1].append(a)
            elif rep in ("flattened_crop", "text_overlay") or "motion" in kind or "element" in kind:
                groups[2][1].append(a)
            else:
                groups[4][1].append(a)

        for g_title, g_items in groups:
            if not g_items:
                continue
            lines.extend([
                f"### {g_title}（共 {len(g_items)} 项）",
                "",
                "| Asset ID | 名称 | 类型 `kind` | 表征 `representation` | 出现次数 | 来源状态 | 版权状态 | 来源推测/证据 | 复刻路径 |",
                "| --- | --- | --- | --- | ---: | --- | --- | --- | --- |",
            ])
            for item in g_items:
                aid = str(item.get("asset_id") or item.get("id") or "-")
                alias = _esc(item.get("display_alias") or item.get("name") or aid)
                occs = item.get("occurrences")
                occ_n = len(occs) if isinstance(occs, list) else int(_safe_float(occs, 1))
                src_st = normalize_source_status(item.get("source_status"))
                rts_st = normalize_rights_status(item.get("rights_status"))
                prov_guess = str(item.get("provenance_guess") or "").strip()
                src_ev = str(item.get("source_evidence") or "").strip()
                prov_col = _esc(" / ".join(p for p in (prov_guess, src_ev) if p) or "-")
                lines.append(
                    f"| `{_esc(aid)}` | {alias} | `{_esc(item.get('kind'))}` | `{_esc(item.get('representation'))}` | "
                    f"{occ_n} | `{src_st}` | `{rts_st}` | {prov_col} | {_esc(_format_recreation_refs(item.get('recreation_refs')))} |"
                )
            lines.append("")
    else:
        lines.append("> 〔工具测量〕资产明细列表为空。")

    # 1.4 Audio / BGM / Voice Provenance
    lines.extend(["", "## 1.4 音频、配乐与人声来源审计〔工具测量 + 诚实未知〕", ""])
    mus_p = _as_dict(audio_prov.get("music"))
    voc_p = _as_dict(audio_prov.get("voice"))
    a_src = normalize_source_status(audio_prov.get("source_status") or mus_p.get("source_status"))
    a_rts = normalize_rights_status(audio_prov.get("rights_status") or mus_p.get("rights_status"))
    lines.extend([
        f"- **来源状态**: `{a_src}` | **版权状态**: `{a_rts}`（除非有确凿元数据/原创声明，Stage-2 默认按须替换配乐处理）",
        f"- **人声存在〔工具测量〕**: `{audio_prov.get('voice_present', voc_p.get('leaning', 'unknown'))}` | **配乐占比**: `{audio_prov.get('music_ratio_pct', '-')}%`",
        f"- **节拍 / 调性〔工具测量〕**: `BPM={audio_prov.get('tempo_bpm', '-')}` | `Key={audio_prov.get('musical_key', '-')}`",
    ])
    stems = audio_prov.get("stems") or audio_prov.get("files")
    if isinstance(stems, dict) and stems:
        stem_str = ", ".join(f"{k}=`{v}`" for k, v in stems.items() if v)
        lines.append(f"- **分离音轨文件〔工具测量〕**: {stem_str or '无'}")
    if audio_prov.get("summary_zh") or audio_prov.get("bgm_guess") or audio_prov.get("provenance_note"):
        lines.append(f"- **来源备注**: {_esc(audio_prov.get('summary_zh') or audio_prov.get('bgm_guess') or audio_prov.get('provenance_note'))}")

    # 1.5 SFX Motifs F1..F36+
    lines.extend(["", "## 1.5 音效母题清单（SFX Motifs）〔工具测量〕", ""])
    if sfx_motifs:
        lines.extend([
            "| Motif ID | 类型/标签 | 次数 | 视觉同步率 | 代表时间点 | 音频切片 | Stage-2 复刻提示 |",
            "| --- | --- | ---: | ---: | --- | --- | --- |",
        ])
        for idx, sm in enumerate(sfx_motifs, start=1):
            mid = str(sm.get("motif_id") or sm.get("asset_id") or sm.get("id") or f"F{idx}")
            lbl = _esc(sm.get("label") or sm.get("type") or "sfx")
            ts_list = sm.get("timestamps") or sm.get("occurrences") or []
            cnt = int(_safe_float(sm.get("count"), len(ts_list) if isinstance(ts_list, list) else 1))
            sync_r = _safe_opt_float(sm.get("sync_rate") if sm.get("sync_rate") is not None else sm.get("sync_with_visual_ratio"))
            sync_s = f"{sync_r * 100:.0f}%" if sync_r is not None and sync_r <= 1.0 else (f"{sync_r:.0f}%" if sync_r is not None else "-")
            sample_ts = []
            if isinstance(ts_list, list):
                for item in ts_list[:5]:
                    t_v = _safe_float(item.get("t") if isinstance(item, dict) else item, -1.0)
                    if t_v >= 0.0:
                        sample_ts.append(format_mmss(t_v))
            slice_ref = f"`{sm.get('audio_slice') or sm.get('file')}`" if (sm.get("audio_slice") or sm.get("file")) else "-"
            note = _esc(sm.get("recreation_note") or sm.get("note") or "使用免版税同类瞬态音效替换")
            lines.append(f"| `{_esc(mid)}` | {lbl} | {cnt} | {sync_s} | {', '.join(sample_ts) or '-'} | {slice_ref} | {note} |")
    else:
        lines.append("> 〔工具测量〕未聚类出独立音效母题。")

    # 1.6 Recreation / Replacement Matrix
    lines.extend([
        "",
        "## 1.6 Stage-2 资产复刻与替换路线矩阵〔工程硬约束〕",
        "",
        "| 版权状态 `rights_status` | Stage-2 允许策略 | 禁止行为 |",
        "| --- | --- | --- |",
        "| `owned_original` / `verified_cc0` | 允许直接参考版式或复用授权资产 | 不可省略来源记录 |",
        "| `commercial_stock_suspected` | 仅学构图/色调/节奏，使用自有或免版权素材库重建 | 严禁直接抠图复用原商用素材 |",
        "| `platform_music_suspected` | 依据实测 BPM/调性/配乐占比替换为清权 BGM | 严禁直接导出使用原 BGM 音轨 |",
        "| `unknown` | 默认按不可直接商用处理：程序化复刻模板 + 替换配乐与音效 | 严禁假设已清权 |",
        "",
    ])
    return "\n".join(lines)


def _render_02_performance_md(
    run_envelope: dict[str, Any],
    performance_timeline: dict[str, Any],
    assets_manifest: dict[str, Any],
) -> str:
    media_id = str(run_envelope.get("media_id") or "")
    title = str(run_envelope.get("title") or run_envelope.get("run_id") or "参考视频")
    shots = [s for s in (performance_timeline.get("shot_performances") or []) if isinstance(s, dict)]
    summary = performance_timeline.get("summary") or {}
    av_list = _normalize_av_list(performance_timeline.get("av_associations"))
    tracks = performance_timeline.get("rhythm_tracks_v2") or {}
    duck = performance_timeline.get("ducking_analysis") or {}
    tm = performance_timeline.get("text_motion_summary") or assets_manifest.get("text_motion_summary") or {}

    lines: list[str] = [
        f"# 02 · 表现层：转场、运镜、镜内动效与视听节律｜{title}",
        "",
        f"> **Schema**: `{SCHEMA_VERSION}` | **Media ID**: `{media_id}` | **镜头总数〔工具测量〕**: `{len(shots)}`",
        "> **数据来源**: 本文件主表为 `〔工具测量〕` 客观信号；经 Agent 复核的镜头类别会在 `shots/shot_*.json` 标注 `agent_judgment`。",
        "",
        "## 2.1 转场统计与精确时序〔工具测量〕",
        "",
    ]

    tr_counts = dict(performance_timeline.get("transition_counts") or summary.get("transition_counts") or {})
    if not tr_counts and shots:
        for sh in shots:
            tr = sh.get("transition_in")
            tname = str(tr.get("type") if isinstance(tr, dict) else (tr or "cut"))
            tr_counts[tname] = tr_counts.get(tname, 0) + 1

    if tr_counts:
        lines.extend(["| 转场类型 | 次数 | 占比 |", "| --- | ---: | ---: |"])
        tot_tr = max(1, sum(int(_safe_float(v, 0)) for v in tr_counts.values()))
        for k, v in sorted(tr_counts.items(), key=lambda kv: -_safe_float(kv[1], 0)):
            c = int(_safe_float(v, 0))
            lines.append(f"| `{_esc(k)}` | {c} | {c / tot_tr * 100:.1f}% |")
        lines.append("")

    # Non-cut transitions (or all transitions if small video)
    tr_rows: list[str] = []
    for pos, sh in enumerate(shots, start=1):
        tr = sh.get("transition_in")
        t_dict = tr if isinstance(tr, dict) else {"type": str(tr or "cut")}
        ttype = str(t_dict.get("type") or "cut")
        if len(shots) <= 20 or ttype not in ("cut", "start"):
            iv = _shot_interval(sh)
            sid = str(sh.get("shot_id") or f"shot_{pos:03d}")
            idx = int(_safe_float(sh.get("index"), pos))
            t_iv = _as_dict(t_dict.get("interval"))
            ts0 = _safe_float(t_dict.get("start_s") if t_dict.get("start_s") is not None else t_iv.get("start_s"), iv["start_s"])
            ts1 = _safe_float(
                t_dict.get("end_s") if t_dict.get("end_s") is not None else t_iv.get("end_s"),
                ts0 + _safe_float(t_dict.get("duration_s") or t_iv.get("duration_s"), 0.0),
            )
            tdur = round(max(0.0, _safe_float(t_dict.get("duration_s") or t_iv.get("duration_s"), ts1 - ts0)), 3)
            score = _safe_opt_float(t_dict.get("score"))
            tr_rows.append(
                f"| `{_esc(sid)}` | #{idx} | `{_esc(ttype)}` | {ts0:.2f}s | {ts1:.2f}s | {tdur:.3f}s | {f'{score:.2f}' if score is not None else '-'} |"
            )
    if tr_rows:
        lines.extend([
            "### 精确转场明细（完整每镜见 `agent/shots/shot_*.json`）",
            "",
            "| Shot ID | 镜号 | 转场类型 | start_s | end_s | duration_s | score |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
            *tr_rows[:40],
            "",
        ])

    # 2.2 Camera & 65-Feature Motion Profile
    lines.extend(["## 2.2 运镜与视觉工艺（65维特征聚合）〔工具测量〕", ""])
    cam_counts = dict(performance_timeline.get("camera_move_counts") or summary.get("camera_move_counts") or {})
    if not cam_counts and shots:
        for sh in shots:
            cm = sh.get("camera_motion") or {}
            mv = str(cm.get("move") or cm.get("support") or cm.get("type") or "fixed")
            cam_counts[mv] = cam_counts.get(mv, 0) + 1
    if cam_counts:
        lines.extend(["| 运镜 / 支撑方式 | 镜头数 | 占比 |", "| --- | ---: | ---: |"])
        tot_c = max(1, sum(int(_safe_float(v, 0)) for v in cam_counts.values()))
        for k, v in sorted(cam_counts.items(), key=lambda kv: -_safe_float(kv[1], 0)):
            c = int(_safe_float(v, 0))
            lines.append(f"| `{_esc(k)}` | {c} | {c / tot_c * 100:.1f}% |")
        lines.append("")

    # Aggregate numeric camera/craft features if present
    feat_buckets: dict[str, list[float]] = {}
    for sh in shots:
        for container in (sh.get("camera_motion") or {}, sh.get("visual_craft") or {}):
            if not isinstance(container, dict):
                continue
            for fk in ("flow_median", "pan_px_per_s", "zoom_per_s", "net_zoom_pct", "parallax_score", "kenburns_score", "face_presence", "edge_density"):
                fv = _safe_opt_float(container.get(fk))
                if fv is not None:
                    feat_buckets.setdefault(fk, []).append(fv)
            for f_key in ("features", "cv_features"):
                feats = container.get(f_key)
                if isinstance(feats, dict):
                    for fk, raw_v in feats.items():
                        fv = _safe_opt_float(raw_v)
                        if fv is not None and fk in ("flow_median", "pan_px_per_s", "zoom_per_s", "parallax_score", "kenburns_score", "face_presence", "local_motion_ratio"):
                            feat_buckets.setdefault(fk, []).append(fv)
    if feat_buckets:
        lines.extend(["| 视觉/光流特征 | 样本镜数 | 中位数 | 最大值 |", "| --- | ---: | ---: | ---: |"])
        for fk, vals in sorted(feat_buckets.items()):
            lines.append(f"| `{fk}` | {len(vals)} | {statistics.median(vals):.3f} | {max(vals):.3f} |")
        lines.append("")

    # 2.3 15fps Intra-shot Element Choreography & Easing Stats
    lines.extend(["## 2.3 15fps 镜内元素编排与缓动统计〔工具测量〕", ""])
    total_me = int(
        _safe_float(
            performance_timeline.get("total_motion_events") or summary.get("total_motion_events"),
            sum(len(sh.get("motion_events") or []) for sh in shots),
        )
    )
    easing_counts = dict(performance_timeline.get("easing_counts") or summary.get("easing_counts") or {})
    slide_counts = dict(performance_timeline.get("slide_counts") or summary.get("slide_counts") or {})
    lines.append(f"- **检出镜内动效事件总数**: `{total_me}`")
    if easing_counts:
        e_str = ", ".join(f"`{k}`={v}" for k, v in sorted(easing_counts.items(), key=lambda kv: -_safe_float(kv[1], 0)))
        lines.append(f"- **缓动曲线分布 (Easing)**: {e_str}")
    if slide_counts:
        s_str = ", ".join(f"`{k}`={v}" for k, v in sorted(slide_counts.items(), key=lambda kv: -_safe_float(kv[1], 0)))
        lines.append(f"- **位移/滑入方向分布 (Slide)**: {s_str}")

    me_rows: list[str] = []
    for pos, sh in enumerate(shots, start=1):
        sid = str(sh.get("shot_id") or f"shot_{pos:03d}")
        for ev in (sh.get("motion_events") or [])[:4]:
            if not isinstance(ev, dict):
                continue
            t_s = _safe_float(ev.get("t_s") if ev.get("t_s") is not None else ev.get("t"), 0.0)
            kind = _esc(ev.get("kind") or ev.get("slide") or ev.get("type") or "motion")
            easing = _esc(ev.get("easing") or "-")
            mag = _safe_opt_float(ev.get("magnitude") if ev.get("magnitude") is not None else ev.get("delta"))
            me_rows.append(f"| `{_esc(sid)}` | {t_s:.2f}s | `{kind}` | `{easing}` | {f'{mag:.2f}' if mag is not None else '-'} |")
            if len(me_rows) >= 20:
                break
        if len(me_rows) >= 20:
            break
    if me_rows:
        lines.extend([
            "",
            "| Shot ID | 时间 t_s | 动效/滑入 | 缓动 Easing | 幅度 |",
            "| --- | ---: | --- | --- | ---: |",
            *me_rows,
        ])
    lines.append("")

    # 2.4 Burst-Tracked Text Enter/Exit Animation + Colors + Coverage
    lines.extend(["## 2.4 Burst 追踪屏幕文字动效与色彩分布〔工具测量〕", ""])
    if tm:
        lines.append(
            f"- **追踪文字轨总数**: `{tm.get('total_tracks', tm.get('total_cues', 0))}` | "
            f"**画面覆盖率**: `{tm.get('coverage_pct', '-')}%`"
        )
        ain = tm.get("anim_in_counts") or {}
        aout = tm.get("anim_out_counts") or {}
        cols = tm.get("fill_counts") or tm.get("colors") or {}
        if isinstance(ain, dict) and ain:
            lines.append("- **入场动效 (anim_in)**: " + ", ".join(f"`{k}`={v}" for k, v in sorted(ain.items(), key=lambda kv: -_safe_float(kv[1], 0))))
        if isinstance(aout, dict) and aout:
            lines.append("- **出场动效 (anim_out)**: " + ", ".join(f"`{k}`={v}" for k, v in sorted(aout.items(), key=lambda kv: -_safe_float(kv[1], 0))))
        if isinstance(cols, dict) and cols:
            lines.append("- **主文字色彩 (colors)**: " + ", ".join(f"`{k}`={v}" for k, v in list(cols.items())[:8]))
    else:
        lines.append("> 〔工具测量〕无 Burst 追踪屏幕文字动效数据。")
    lines.append("")

    # 2.5 Audiovisual Association Graph (with Circular-Shift Baseline!)
    lines.extend([
        "## 2.5 视听关联图谱（循环移位随机基线检验）〔工具测量〕",
        "",
        "> **统计口径**: 所有视听卡点/对齐率均与 **循环移位随机基线 (Circular-Shift Baseline)** 对照；仅当 `统计显著 = 是` 时才视为真实成立的剪辑/动效对齐规律。",
        "",
    ])
    if av_list:
        lines.extend([
            "| 关联对 (`pair`) | 实测命中率 | 随机基线 | 净超额 (`excess_pct`) | Z-score | 样本量 N | 统计显著 | 代表性案例 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
        ])
        for row in av_list:
            pair = _esc(row.get("pair") or row.get("name") or "-")
            meas = _safe_float(row.get("measured_rate"), 0.0)
            base = _safe_float(row.get("baseline_mean"), 0.0)
            exc = _safe_opt_float(row.get("excess_pct"))
            if exc is None:
                exc = round((meas - base) * 100.0, 1)
            z = _safe_float(row.get("z_score"), 0.0)
            n_samp = int(_safe_float(row.get("sample_n"), 0))
            elev = bool(row.get("statistically_elevated")) or (z >= 2.0 and exc > 0.0)
            ex_list = row.get("examples") or []
            ex_parts: list[str] = []
            if isinstance(ex_list, list):
                for ex_item in ex_list[:3]:
                    if isinstance(ex_item, dict):
                        t_l = ex_item.get("time_label") or format_mmss(_safe_float(ex_item.get("t")))
                        cue = str(ex_item.get("cue") or ex_item.get("sentence_cue") or ex_item.get("shot_id") or "")
                        ex_parts.append(f"{t_l}({cue})" if cue else str(t_l))
                    elif ex_item:
                        ex_parts.append(str(ex_item))
            sign = "+" if exc > 0 else ""
            lines.append(
                f"| `{pair}` | {meas * 100:.1f}% | {base * 100:.1f}% | **{sign}{exc:.1f}%** | {z:.2f} | {n_samp} | {'是' if elev else '否'} | {_esc('；'.join(ex_parts) or '-')} |"
            )
    else:
        lines.append("> 〔工具测量〕无视听关联实测数据。")
    lines.append("")

    # 2.6 10-Track Rhythm Summary & Ducking Analysis
    lines.extend(["## 2.6 10 轨节奏图谱摘要与配乐让位（Ducking）〔工具测量〕", ""])
    dur = _safe_float(tracks.get("duration") or run_envelope.get("duration_s"), 0.0)
    f0_pts = [p[1] for p in (tracks.get("prosody_pitch_curve") or []) if isinstance(p, (list, tuple)) and len(p) >= 2 and _safe_opt_float(p[1]) not in (None, 0.0)]
    lines.extend([
        f"- **全长**: `{dur:.1f}s` (`{format_mmss(dur)}`) | **切镜数**: `{len(tracks.get('cuts') or [])}` | **停顿数 (≥0.4s)**: `{len(tracks.get('pauses') or [])}`",
        f"- **配乐段数**: `{len(tracks.get('music_segments') or [])}` | **配乐换段点**: `{len(tracks.get('music_section_changes') or [])}` | **节拍点**: `{len(tracks.get('beats') or [])}`",
        f"- **音效事件数**: `{len(tracks.get('sfx_events') or [])}` | **有效基频 F0 采样点**: `{len(f0_pts)}` {'（无人声/无基频）' if not f0_pts else ''}",
    ])
    if duck.get("measured"):
        d_db = duck.get("ducking_db")
        solo_s = _safe_float(duck.get("solo_music_seconds"), 0.0)
        voice_s = _safe_float(duck.get("voice_seconds"), 0.0)
        lines.append(
            f"- **配乐让位实测 (Ducking)**: 无人声配乐 `{duck.get('music_without_voice_db')} dB` vs 有人声配乐 `{duck.get('music_with_voice_db')} dB` "
            f"→ **让位差 `{d_db} dB`**（有人声样本 `{voice_s}s` / 纯配乐样本 `{solo_s}s`）"
        )
        if duck.get("low_sample_warning") or solo_s < 20.0:
            lines.append(f"  - ⚠️ **低样本量警告〔工具测量〕**: 纯配乐无人声样本仅 `{solo_s}s`（< 20s），Ducking 分贝差仅供参考，切勿过度外推。")
    else:
        reason = _esc(duck.get("reason") or "缺少分轨或纯配乐样本不足，未测出 Ducking 分贝差")
        lines.append(f"- **配乐让位实测 (Ducking)**: ⚠️ 未实测 / 低样本警告 — {reason}")
    lines.append("")
    return "\n".join(lines)


def _render_03_structure_md(
    run_envelope: dict[str, Any],
    structure_blueprint: dict[str, Any],
) -> str:
    media_id = str(run_envelope.get("media_id") or "")
    title = str(run_envelope.get("title") or run_envelope.get("run_id") or "参考视频")
    hook_m = structure_blueprint.get("opening_hook") or {}
    peaks = [p for p in (structure_blueprint.get("highlight_peaks") or []) if isinstance(p, dict)]
    rehook_cands = [c for c in (structure_blueprint.get("rehook_candidates") or []) if isinstance(c, dict)]
    end_m = structure_blueprint.get("ending_forensics") or {}
    b_cands = [b for b in (structure_blueprint.get("boundary_candidates") or []) if isinstance(b, dict)]
    hf = structure_blueprint.get("human_feel_measured") or structure_blueprint.get("human_feel") or {}
    s2 = structure_blueprint.get("stage2_constraints") or {}
    aj = _extract_agent_judgment(structure_blueprint)

    review_applied = bool(aj.get("review_applied"))
    skeleton = str(aj.get("structure_skeleton") or "").strip()
    segments = [s for s in (aj.get("segments") or []) if isinstance(s, dict)]
    rehooks = [r for r in (aj.get("rehooks") or []) if isinstance(r, dict)]
    rr = _as_dict(aj.get("rhythm_rules"))
    pnotes = _as_dict(aj.get("production_notes"))
    hook_r = _as_dict(aj.get("hook_review"))
    end_r = _as_dict(aj.get("ending_review"))
    effect_lib = list(aj.get("effect_library") or pnotes.get("effect_library_entries") or [])

    lines: list[str] = [
        f"# 03 · 结构层：开篇钩子、说服骨架、高光反转、结尾与 Stage-2 约束｜{title}",
        "",
        f"> **Schema**: `{SCHEMA_VERSION}` | **Media ID**: `{media_id}` | **复核状态**: {'已应用 Agent 复核' if review_applied else '待 Agent 填写 `agent/review_contract.json`'}",
        "> **版权与溯源**: 所有 Agent 结构判断须引用 `evidence_ids`，并用自己的话转述说服逻辑，不整句照录原文案。",
        "",
        "## 3.1 开篇三轨取证（Opening Hook Forensics）",
        "",
        "### 工具测量〔工具测量〕",
        f"- **考察窗口**: `0:00–{format_mmss(_safe_float(hook_m.get('window_s'), 3.0))}`",
        f"- **视觉轨**: {_format_track_summary(hook_m.get('visual_track') or hook_m.get('summary'))}",
        f"- **音频/BGM/音效轨**: {_format_track_summary(hook_m.get('audio_track'))}",
        f"- **口播/文字轨**: {_format_track_summary(hook_m.get('verbal_track') or hook_m.get('content_track'))}",
        "",
        "### Agent 开篇复核〔Agent 判断〕",
    ]
    if hook_r and any(
        hook_r.get(k)
        for k in (
            "hook_type",
            "formula_id",
            "mechanism",
            "verdict",
            "diagnosis",
            "score_breakdown",
            "visual_hook",
            "audio_hook",
            "content_hook",
        )
    ):
        lines.extend([
            f"- **钩子公式**: `{_esc(hook_r.get('hook_type') or hook_r.get('formula_id'))}`",
            f"- **生效机制**: {_esc(hook_r.get('mechanism') or hook_r.get('content_hook'))}",
            f"- **综合结论**: {_esc(hook_r.get('verdict') or hook_r.get('diagnosis'))}",
            f"- **证据引用 (`evidence_ids`)**: {', '.join(f'`{e}`' for e in (hook_r.get('evidence_ids') or [])) or '（未填写）'}",
        ])
    else:
        lines.append("> 〔待填写〕在 `agent/review_contract.json -> structure_tasks.hook` 中补充开篇判断并引用 `evidence_ids`。")

    # 3.2 Persuasion & Segment Skeleton
    lines.extend([
        "",
        "## 3.2 说服结构与段落骨架",
        "",
        f"**结构骨架〔Agent 判断〕**: `{skeleton or '（待填写）'}`",
        "",
    ])
    if segments:
        lines.extend([
            "| 时间〔工具测量〕 | 段落〔Agent 判断〕 | 作用〔Agent 判断〕 | 说服逻辑〔Agent 判断〕 | 衔接〔Agent 判断〕 | 切镜/分〔工具〕 | 语速〔工具〕 | 配乐%〔工具〕 | `evidence_ids` |",
            "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
        ])
        for seg in segments:
            meas = _as_dict(seg.get("measured"))
            trange = str(seg.get("time_range") or f"{format_mmss(_safe_float(seg.get('start_s')))}–{format_mmss(_safe_float(seg.get('end_s')))}")
            ev_s = ", ".join(f"`{e}`" for e in (seg.get("evidence_ids") or [])) or "-"
            share_lbl = seg.get("share_label") or meas.get("share_label") or "-"
            cpm_v = seg.get("cuts_per_min") if seg.get("cuts_per_min") is not None else meas.get("cuts_per_min", "-")
            chpm_v = seg.get("chars_per_min") if seg.get("chars_per_min") is not None else meas.get("chars_per_min", "-")
            mpct_v = seg.get("music_ratio_pct") if seg.get("music_ratio_pct") is not None else meas.get("music_ratio_pct", "-")
            lines.append(
                f"| {trange} ({_esc(share_lbl)}) | {_esc(seg.get('title'))} | {_esc(seg.get('role'))} | "
                f"{_esc(seg.get('persuasion'))} | {_esc(seg.get('transition_to_next'))} | "
                f"{cpm_v} | {chpm_v} | {mpct_v}% | {ev_s} |"
            )
    else:
        lines.append("> 〔待填写〕请参考下方工具候选换段点，在 `agent/review_contract.json -> structure_tasks.segments` 中完成结构分段。")

    if b_cands:
        lines.extend(["", "### 多信号共振换段候选〔工具测量〕", "", "| 时间 | 共振信号数 | 触发信号 | 详情 |", "| --- | ---: | --- | --- |"])
        for c in b_cands[:16]:
            t_lbl = str(c.get("time_label") or format_mmss(_safe_float(c.get("t"))))
            sigs = " + ".join(str(x) for x in (c.get("signals") or []))
            dets = "；".join(str(x) for x in (c.get("details") or [])[:4])
            lines.append(f"| `{t_lbl}` | {int(_safe_float(c.get('signal_count'), len(c.get('signals') or [])))} | {_esc(sigs)} | {_esc(dets)} |")

    # 3.3 Highlight Peaks
    lines.extend(["", "## 3.3 多模态高光峰值（Highlight Peaks）〔工具测量〕", ""])
    if peaks:
        lines.extend(["| Peak ID | 时间 | 峰值分 | 共振信号 | 关联镜头 | 说明 |", "| --- | --- | ---: | --- | --- | --- |"])
        for idx, pk in enumerate(peaks, start=1):
            pid = str(pk.get("event_id") or pk.get("peak_id") or pk.get("id") or f"peak_{idx:02d}")
            pt = _safe_float(pk.get("t") if pk.get("t") is not None else pk.get("t_s"), 0.0)
            sigs = " / ".join(str(s) for s in (pk.get("signals") or pk.get("contributing_signals") or []))
            sc_v = _safe_float(pk.get("score") if pk.get("score") is not None else pk.get("composite_z"), 0.0)
            lines.append(
                f"| `{_esc(pid)}` | `{format_mmss(pt)}` ({pt:.1f}s) | {sc_v:.2f} | "
                f"{_esc(sigs)} | `{_esc(pk.get('shot_id'))}` | {_esc(pk.get('label') or pk.get('summary') or pk.get('reason'))} |"
            )
    else:
        lines.append("> 〔工具测量〕未检出明显多模态高光峰值。")

    # 3.4 Twists & Re-hooks
    lines.extend(["", "## 3.4 反转与再钩（Twists & Re-hooks）", "", "### 工具候选再钩点〔工具测量〕", ""])
    if rehook_cands:
        lines.extend(["| Candidate ID | 时间 | 候选类型 | 分值 | 信号/线索 |", "| --- | --- | --- | ---: | --- |"])
        for idx, rc in enumerate(rehook_cands, start=1):
            cid = str(rc.get("event_id") or rc.get("candidate_id") or rc.get("id") or f"cand_{idx:02d}")
            rt = _safe_float(rc.get("t") if rc.get("t") is not None else rc.get("t_s"), 0.0)
            lines.append(
                f"| `{_esc(cid)}` | `{format_mmss(rt)}` | `{_esc(rc.get('type') or rc.get('kind'))}` | "
                f"{_safe_float(rc.get('score'), 0.0):.2f} | {_esc(rc.get('cue') or rc.get('summary') or rc.get('note'))} |"
            )
    else:
        lines.append("> 〔工具测量〕无自动检出的再钩候选点。")

    lines.extend(["", "### Agent 确认再钩与反转点〔Agent 判断〕", ""])
    if rehooks:
        lines.extend(["| 时间 | 类型 | 说明与机制 | `evidence_ids` |", "| --- | --- | --- | --- |"])
        for rh in sorted(rehooks, key=lambda r: _safe_float(r.get("t") if r.get("t") is not None else r.get("t_s"))):
            rt = _safe_float(rh.get("t") if rh.get("t") is not None else rh.get("t_s"), 0.0)
            ev_s = ", ".join(f"`{e}`" for e in (rh.get("evidence_ids") or [])) or "-"
            note = " / ".join(p for p in (str(rh.get("note") or "").strip(), str(rh.get("mechanism") or "").strip()) if p)
            lines.append(f"| `{format_mmss(rt)}` | `{_esc(rh.get('type'))}` | {_esc(note)} | {ev_s} |")
    else:
        lines.append("> 〔待填写〕在 `agent/review_contract.json -> structure_tasks.rehooks` 中标注确认的再钩点。")

    # 3.5 Ending & CTA Forensics
    lines.extend([
        "",
        "## 3.5 结尾与 CTA 取证（Ending Forensics）",
        "",
        f"- **工具测量〔工具测量〕**: 尾段窗口 `{_safe_float(end_m.get('window_s'), 10.0):.1f}s` | 尾镜时长 `{end_m.get('final_shot_duration_s', '-')}s` | 配乐淡出 `{end_m.get('music_fade', '-')}` | 摘要: {_esc(end_m.get('summary'))}",
    ])
    if end_r and any(end_r.get(k) for k in ("ending_type", "cta_mechanism", "verdict")):
        ev_s = ", ".join(f"`{e}`" for e in (end_r.get("evidence_ids") or [])) or "（未填写）"
        lines.append(
            f"- **Agent 结尾复核〔Agent 判断〕**: 类型 `{_esc(end_r.get('ending_type'))}` | CTA 机制: {_esc(end_r.get('cta_mechanism'))} | 结论: {_esc(end_r.get('verdict'))} | `evidence_ids`: {ev_s}"
        )
    else:
        lines.append("- **Agent 结尾复核〔Agent 判断〕**: （待填写）")

    # 3.6 Human-feel & Stage-2 Constraints
    lines.extend(["", "## 3.6 真人感实测指标与 Stage-2 制作约束", ""])
    if hf and hf.get("has_speech"):
        sc = hf.get("sentence_chars") or {}
        ps = hf.get("prosody_summary") or {}
        fp = hf.get("first_person_judgments") or {}
        nums = hf.get("numbers") or {}
        lines.extend([
            f"- **口播句长〔工具测量〕**: 中位 `{sc.get('median', '-')}` 字 | 5–15 字短句占比 `{round(_safe_float(sc.get('in_5_15_ratio')) * 100, 1)}%`",
            f"- **第一人称判断占比〔工具测量〕**: `{round(_safe_float(fp.get('ratio')) * 100, 1)}%` ({fp.get('count', 0)} 处) | **数字密度**: `{nums.get('per_minute', '-')}` 个/分",
            f"- **语速与基频〔工具测量〕**: 语速中位 `{ps.get('rate_median', '-')}` 字/分 | ≥0.5s 停顿 `{ps.get('pause_ge_0_5s_count', 0)}` 处 | F0 中位 `{ps.get('f0_median_hz', '未测出')}` Hz",
        ])
        if hf.get("pitch_warning"):
            lines.append(f"  - ⚠️ **基频提醒**: {_esc(hf.get('pitch_warning'))}")
    else:
        lines.append(f"- **真人感/口播〔工具测量〕**: {_esc(hf.get('pitch_warning') or '本片无口播或未采集语速韵律特征。')}")

    if s2:
        lines.extend([
            "",
            "### Stage-2 写作 / 配音 / 剪辑硬约束 JSON",
            "```json",
            json.dumps(s2, ensure_ascii=False, indent=2),
            "```",
        ])

    # 3.7 Rhythm Rules & Effect Library Specs
    lines.extend(["", "## 3.7 节奏规律与可收录效果库规格〔Agent 判断〕", ""])
    rule_fields = [
        ("快慢交替", rr.get("fast_slow_alternation")),
        ("换段信号", rr.get("boundary_signal_summary")),
        ("再钩间隔", rr.get("rehook_interval_analysis")),
        ("配乐用法", rr.get("music_usage_pattern")),
        ("语速变化", rr.get("speech_rate_changes")),
    ]
    if any(v for _, v in rule_fields) or rr.get("reusable_rules"):
        for lbl, val in rule_fields:
            if val:
                lines.append(f"- **{lbl}**: {_esc(val)}")
        reusable = [str(x).strip() for x in (rr.get("reusable_rules") or []) if str(x).strip()]
        if reusable:
            lines.append("- **可抄核心规律**:")
            for i_r, r_txt in enumerate(reusable, start=1):
                lines.append(f"  {i_r}. {r_txt}")
    else:
        lines.append("> 〔待填写〕在 `agent/review_contract.json -> structure_tasks.rhythm_rules` 中填写节奏规律。")

    lines.extend(["", "### 效果库规格清单 (Effect Library)〔Agent 判断〕", ""])
    if effect_lib:
        lines.extend(["| Effect ID | 名称 | 类别 | 触发时机 | 关键参数 / 配方 | `evidence_ids` |", "| --- | --- | --- | --- | --- | --- |"])
        for idx, ef in enumerate(effect_lib, start=1):
            if not isinstance(ef, dict):
                continue
            eid = str(ef.get("effect_id") or ef.get("id") or f"EF{idx:02d}")
            ev_s = ", ".join(f"`{e}`" for e in (ef.get("evidence_ids") or [])) or "-"
            recipe = " / ".join(p for p in (str(ef.get("params") or "").strip(), str(ef.get("recreation_recipe") or ef.get("recipe") or "").strip()) if p)
            lines.append(
                f"| `{_esc(eid)}` | {_esc(ef.get('name'))} | `{_esc(ef.get('category'))}` | {_esc(ef.get('trigger'))} | {_esc(recipe)} | {ev_s} |"
            )
    else:
        lines.append("> 〔待填写〕暂无已收录效果规格。")
    lines.append("")
    return "\n".join(lines)


def _render_index_md(
    *,
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
    shot_cards: list[dict[str, Any]],
    file_tokens: dict[str, int],
    validation_warnings: list[str],
) -> str:
    media_id = str(run_envelope.get("media_id") or "")
    run_id = str(run_envelope.get("run_id") or "")
    title = str(run_envelope.get("title") or run_id or "参考视频")
    dur = round(_safe_float(run_envelope.get("duration_s"), 0.0), 3)
    aj = _extract_agent_judgment(structure_blueprint)
    review_applied = bool(aj.get("review_applied"))
    templates = list(assets_manifest.get("template_clusters") or [])
    assets = list(assets_manifest.get("assets") or [])
    peaks = list(structure_blueprint.get("highlight_peaks") or [])
    rehook_cands = list(structure_blueprint.get("rehook_candidates") or [])
    av_list = _normalize_av_list(performance_timeline.get("av_associations"))
    elev_av = [a for a in av_list if bool(a.get("statistically_elevated")) or (_safe_float(a.get("z_score")) >= 2.0 and _safe_float(a.get("excess_pct")) > 0.0)]

    # Safe YAML frontmatter (json.dumps guarantees valid YAML 1.2 scalars)
    fm_lines = [
        "---",
        f"schema_version: {json.dumps(SCHEMA_VERSION)}",
        f"media_id: {json.dumps(media_id)}",
        f"run_id: {json.dumps(run_id)}",
        f"title: {json.dumps(title, ensure_ascii=False)}",
        f"duration_s: {dur}",
        f"shots: {len(shot_cards)}",
        f"review_applied: {'true' if review_applied else 'false'}",
        f"templates: {len(templates)}",
        f"assets_count: {len(assets)}",
        f"peaks_count: {len(peaks)}",
        f"rehook_candidates_count: {len(rehook_cands)}",
        f"generated_at: {json.dumps(utc_now_iso())}",
        "---",
    ]

    shots_total_tok = sum(v for k, v in file_tokens.items() if k.startswith("agent/shots/"))
    avg_shot_tok = round(shots_total_tok / max(1, len(shot_cards))) if shot_cards else 0
    shot_glob = f"agent/shots/shot_001.json..shot_{len(shot_cards):03d}.json" if shot_cards else "agent/shots/ (0 shots)"

    # Open uncertainties
    uncertainties: list[str] = []
    if not review_applied:
        uncertainties.append("`review_applied=false`: 尚未完成一次性多模态复核，请填写 `agent/review_contract.json` 并运行 `apply_v2_review`。")
    unknown_rights = sum(
        1 for item in [*templates, *assets] if isinstance(item, dict) and normalize_rights_status(item.get("rights_status")) == "unknown"
    )
    if unknown_rights:
        uncertainties.append(f"`{unknown_rights}` 项视觉模板/资产的版权状态为 `unknown`，Stage-2 默认按须重建/替换处理。")
    low_conf_shots = sum(1 for c in shot_cards if _safe_float(c.get("confidence"), 1.0) < 0.72 and c.get("production_source") != "agent_judgment")
    if low_conf_shots:
        uncertainties.append(f"`{low_conf_shots}` 个低置信度镜头（confidence < 0.72）待人工/Agent 复核类别。")
    duck = performance_timeline.get("ducking_analysis") or {}
    if not duck.get("measured") or duck.get("low_sample_warning"):
        uncertainties.append("配乐让位 (Ducking) 存在低样本量或未实测提醒，详见 `agent/02_performance_motion_rhythm.md`。")
    hf = structure_blueprint.get("human_feel_measured") or structure_blueprint.get("human_feel") or {}
    if hf.get("pitch_warning"):
        uncertainties.append(f"基频 F0 提示: {_esc(hf.get('pitch_warning'))}")
    for w in validation_warnings:
        uncertainties.append(f"[复核校验警告] {w}")

    skeleton = str(aj.get("structure_skeleton") or "").strip() or "（待复核填写）"
    reusable = list((aj.get("rhythm_rules") or {}).get("reusable_rules") or [])[:3]

    body = [
        "",
        f"# Video-REA-Studio v2.0 Agent 工程索引｜{title}",
        "",
        "> **渐进式披露导航 (Progressive Disclosure)**: 先读本索引定位目标维度，再按需加载对应 Markdown 或 JSON，避免一次性塞爆上下文窗口。",
        "",
        "## 文件地图（Path · Token 估算 · 何时读取）",
        "",
        "| Path | ~Tokens | 内容与按需读取时机 |",
        "| --- | ---: | --- |",
        f"| `agent/01_assets_and_provenance.md` | ~{file_tokens.get('agent/01_assets_and_provenance.md', 0)} | 维度一完整报告：模板 `T1..Tk`、嵌入/贴纸/动效/RGBA 资产、音频版权与 SFX 母题（做资产替换/美术筹备时读） |",
        f"| `agent/02_performance_motion_rhythm.md` | ~{file_tokens.get('agent/02_performance_motion_rhythm.md', 0)} | 维度二完整报告：转场、运镜、15fps 镜内动效、花字追踪、视听关联随机基线检验、10轨与 Ducking（做剪辑/动效参数时读） |",
        f"| `agent/03_structure_hook_twist_ending.md` | ~{file_tokens.get('agent/03_structure_hook_twist_ending.md', 0)} | 维度三完整报告：开篇三轨、说服结构骨架、高光峰值、反转再钩、结尾 CTA 与 Stage-2 写作/配音约束（写脚本与排节奏时读） |",
        f"| `agent/review_contract.json` | ~{file_tokens.get('agent/review_contract.json', 0)} | 统一一次性复核契约：模板来源、低置信镜头、分段/再钩/Hook/结尾与效果库（多模态 Agent 复核时读写） |",
        f"| `agent/assets_manifest.json` | ~{file_tokens.get('agent/assets_manifest.json', 0)} | 维度一结构化机器 JSON（程序化消费资产 BOM 与模板元数据时读） |",
        f"| `agent/performance_timeline.json` | ~{file_tokens.get('agent/performance_timeline.json', 0)} | 维度二结构化机器 JSON（程序化消费 10 轨曲线、AV 关联与每镜运动数据时读） |",
        f"| `agent/structure_blueprint.json` | ~{file_tokens.get('agent/structure_blueprint.json', 0)} | 维度三结构化机器 JSON（程序化消费分段、高光、Stage-2 约束与完整逐字上下文时读） |",
        f"| `{shot_glob}` | ~{shots_total_tok} (均 ~{avg_shot_tok}/镜) | 单镜全量工程卡：转场/运镜/15fps动效/重叠文字/SFX/模板/ASR 与帧图路径（仅按 `shot_id` 点查特定镜头时读） |",
        "| `human/atlas.html` · `overview_atlas.png` · `rhythm_atlas.png` | 人类图谱 | 给产品经理/编导看的极简交互图谱与静态高清图（不含完整逐字稿与工程日志） |",
        "",
        "## Stage-2 快速交接摘要",
        "",
        f"- **〔工具测量〕规模与节律**: 全长 `{format_mmss(dur)}` (`{dur:.1f}s`) · `{len(shot_cards)}` 镜 · `{len(templates)}` 视觉模板 · `{len(peaks)}` 高光峰值 · `{len(rehook_cands)}` 再钩候选。",
        "- **〔工具测量〕显著视听对齐**: "
        + (", ".join(f"`{a.get('pair')}` (+{_safe_float(a.get('excess_pct')):.1f}%, z={_safe_float(a.get('z_score')):.1f})" for a in elev_av[:3]) if elev_av else "无显著高于随机基线的强制卡点（按语义/句首推进即可）。"),
        f"- **〔Agent 判断〕结构骨架**: `{skeleton}`",
        f"- **〔Agent 判断〕确认再钩数**: `{len(aj.get('rehooks') or [])}` 处",
    ]
    if reusable:
        body.append("- **〔Agent 判断〕Top 可抄规律**: " + " / ".join(str(r) for r in reusable))

    body.extend(["", "## 未决不确定项与风险清单 (Open Uncertainties)", ""])
    if uncertainties:
        for u in uncertainties:
            body.append(f"- {u}")
    else:
        body.append("- 当前无未决告警，所有已填复核条目均通过 `evidence_ids` 校验。")
    body.append("")
    return "\n".join([*fm_lines, *body])


def _compute_sample_triplets_sec(start_s: float, end_s: float) -> list[float]:
    """Return steady interior sampling timestamps at [20%, 50%, 80%] of a shot interval."""
    s0 = max(0.0, float(start_s))
    s1 = max(s0, float(end_s))
    dur = s1 - s0
    return [
        round(s0 + dur * 0.20, 3),
        round(s0 + dur * 0.50, 3),
        round(s0 + dur * 0.80, 3),
    ]


def _select_preferred_frame_ref(media_refs: dict[str, Any]) -> str | None:
    """Prefer steady interior frames (`steady_frame`/`mid_frame`) over dissolve-prone `first_frame`."""
    for key in ("steady_frame", "mid_frame", "first_frame", "strip"):
        val = media_refs.get(key)
        if val:
            s_val = str(val).strip()
            if s_val:
                return s_val
    return None


# ---------------------------------------------------------------------------
# Review Contract Builder & Evidence Validation / Merge (`apply_v2_review`)
# ---------------------------------------------------------------------------
def _build_review_contract(
    *,
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
    shot_cards: list[dict[str, Any]],
    visual_sheets: dict[str, str | None],
    validation_warnings: list[str] | None = None,
) -> dict[str, Any]:
    media_id = str(run_envelope.get("media_id") or "")
    run_id = str(run_envelope.get("run_id") or "")
    templates = [t for t in (assets_manifest.get("template_clusters") or []) if isinstance(t, dict)]
    aj = _extract_agent_judgment(structure_blueprint)
    pnotes = _as_dict(aj.get("production_notes"))
    rr = _as_dict(aj.get("rhythm_rules"))
    hook_r = _as_dict(aj.get("hook_review"))
    end_r = _as_dict(aj.get("ending_review"))

    tpl_tasks: list[dict[str, Any]] = []
    for idx, tpl in enumerate(templates, start=1):
        aid = str(tpl.get("asset_id") or tpl.get("id") or f"T{idx}")
        mems = [str(m) for m in (tpl.get("member_shot_ids") or [])]
        ev_ids = list(dict.fromkeys(list(tpl.get("evidence_ids") or []) or [aid, *mems[:3]]))
        is_rev = tpl.get("review_source") == "agent_judgment"
        tpl_tasks.append({
            "asset_id": aid,
            "display_alias": str(tpl.get("display_alias") or aid),
            "occurrence_count": int(_safe_float(tpl.get("occurrence_count"), len(mems) or 1)),
            "exemplar_image": tpl.get("exemplar_image"),
            "current_production_label": _format_label(tpl.get("production_label")),
            "current_source_status": normalize_source_status(tpl.get("source_status")),
            "current_rights_status": normalize_rights_status(tpl.get("rights_status")),
            # Agent editable slots
            "confirmed_alias": str(tpl.get("display_alias") or "") if is_rev else "",
            "confirmed_production_label": _format_label(tpl.get("production_label")) if is_rev else "",
            "source_status": normalize_source_status(tpl.get("source_status")) if is_rev else "",
            "rights_status": normalize_rights_status(tpl.get("rights_status")) if is_rev else "",
            "provenance_guess": str(tpl.get("provenance_guess") or ""),
            "recreation_note": str(tpl.get("recreation_note") or ""),
            "evidence_ids": ev_ids,
        })

    uncertain_tasks: list[dict[str, Any]] = []
    for card in shot_cards:
        conf = _safe_float(card.get("confidence"), 1.0)
        is_rev = card.get("production_source") == "agent_judgment"
        if conf < 0.72 or is_rev:
            iv = _as_dict(card.get("interval"))
            s0 = _safe_float(iv.get("start_s"), 0.0)
            s1 = _safe_float(iv.get("end_s"), s0)
            triplets = list(card.get("sample_triplets_sec") or _compute_sample_triplets_sec(s0, s1))
            uncertain_tasks.append({
                "shot_id": card["shot_id"],
                "index": card["index"],
                "interval": card["interval"],
                "current_label": card["signal_production_label"] or card["production_label"],
                "confidence": conf,
                "frame_ref": _select_preferred_frame_ref(_as_dict(card.get("media_refs"))),
                "sample_triplets_sec": triplets,
                # Agent editable slots
                "confirmed_label": card["production_label"] if is_rev else "",
                "shot_size": card.get("shot_size") or "",
                "narrative_function_tag": card.get("narrative_function_tag") or "",
                "notes": card.get("review_notes") or "",
                "evidence_ids": [card["shot_id"]],
            })

    # Pre-populate structure tasks ensuring every judgment carries evidence_ids
    pre_segments: list[dict[str, Any]] = []
    for seg in aj.get("segments") or []:
        if isinstance(seg, dict):
            s_copy = dict(seg)
            s_copy.setdefault("evidence_ids", [])
            pre_segments.append(s_copy)

    pre_rehooks: list[dict[str, Any]] = []
    for rh in aj.get("rehooks") or []:
        if isinstance(rh, dict):
            r_copy = dict(rh)
            r_copy.setdefault("evidence_ids", [])
            pre_rehooks.append(r_copy)

    pre_effects: list[dict[str, Any]] = []
    for ef in (aj.get("effect_library") or pnotes.get("effect_library_entries") or []):
        if isinstance(ef, dict):
            e_copy = dict(ef)
            e_copy.setdefault("evidence_ids", [])
            pre_effects.append(e_copy)

    first_shots = [c["shot_id"] for c in shot_cards[:2]]
    last_shots = [shot_cards[-1]["shot_id"]] if shot_cards else []
    peaks = [p for p in (structure_blueprint.get("highlight_peaks") or []) if isinstance(p, dict)]
    rehook_cands = [c for c in (structure_blueprint.get("rehook_candidates") or []) if isinstance(c, dict)]

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "media_id": media_id,
        "run_id": run_id,
        "review_applied": bool(aj.get("review_applied")),
        "instructions": (
            "一次性 v2.0 多模态复核契约：先看 visual_sheets（unique_assets_sheet.jpg + storyboard_clean.jpg），"
            "再结合 agent/01..03 报告填写下方字段并调用 apply_v2_review(out_dir)。"
            "硬性要求：1) 每条 Agent 判断必须引用真实存在的 evidence_ids（shot_id / asset_id / peak_id）；"
            "2) 版权与来源未核实必须填 unknown；3) 结构与说服描述须用自己的话转述，不整句照录原文案。"
        ),
        "visual_sheets": visual_sheets,
        "evidence_id_catalog": {
            "media_id": media_id,
            "shot_ids_count": len(shot_cards),
            "sample_shot_ids": [c["shot_id"] for c in shot_cards[:5]],
            "template_ids": [str(t.get("asset_id") or t.get("id") or "") for t in templates],
            "peak_ids": [str(p.get("event_id") or p.get("peak_id") or p.get("id") or "") for p in peaks],
            "rehook_candidate_ids": [str(c.get("event_id") or c.get("candidate_id") or c.get("id") or "") for c in rehook_cands],
        },
        "template_provenance_tasks": tpl_tasks,
        "uncertain_shot_tasks": uncertain_tasks,
        "structure_tasks": {
            "hook": {
                "hook_type": str(hook_r.get("hook_type") or ""),
                "score_breakdown": dict(hook_r.get("score_breakdown") or {}),
                "mechanism": str(hook_r.get("mechanism") or ""),
                "verdict": str(hook_r.get("verdict") or ""),
                "evidence_ids": list(hook_r.get("evidence_ids") or first_shots),
            },
            "structure_skeleton": str(aj.get("structure_skeleton") or ""),
            "segments": pre_segments,
            "rehooks": pre_rehooks,
            "ending": {
                "ending_type": str(end_r.get("ending_type") or ""),
                "cta_mechanism": str(end_r.get("cta_mechanism") or ""),
                "verdict": str(end_r.get("verdict") or ""),
                "evidence_ids": list(end_r.get("evidence_ids") or last_shots),
            },
            "rhythm_rules": {
                "fast_slow_alternation": str(rr.get("fast_slow_alternation") or ""),
                "boundary_signal_summary": str(rr.get("boundary_signal_summary") or ""),
                "rehook_interval_analysis": str(rr.get("rehook_interval_analysis") or ""),
                "music_usage_pattern": str(rr.get("music_usage_pattern") or ""),
                "speech_rate_changes": str(rr.get("speech_rate_changes") or ""),
                "reusable_rules": list(rr.get("reusable_rules") or []),
                "evidence_ids": list(rr.get("evidence_ids") or []),
            },
            "production_notes": dict(pnotes),
            "effect_library": pre_effects,
        },
        "validation_warnings": list(validation_warnings or []),
    }


def _collect_valid_evidence_ids(
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
) -> set[str]:
    """Build the canonical set of valid evidence_ids strictly from measured artifacts."""
    _ = run_envelope  # media_id alone is not a granular measured artifact evidence ID
    valid: set[str] = set()

    def _add_id(raw_id: Any) -> None:
        if isinstance(raw_id, str):
            s = raw_id.strip()
            if s:
                valid.add(s)

    for sh in performance_timeline.get("shot_performances") or []:
        if isinstance(sh, dict):
            _add_id(sh.get("shot_id") or sh.get("id"))
            for me in sh.get("motion_events") or []:
                if isinstance(me, dict):
                    _add_id(me.get("event_id") or me.get("id"))
            for sc in sh.get("linked_scenes") or []:
                if isinstance(sc, dict):
                    _add_id(sc.get("scene_id") or sc.get("id"))

    for tpl in assets_manifest.get("template_clusters") or []:
        if isinstance(tpl, dict):
            _add_id(tpl.get("asset_id") or tpl.get("id"))

    for a in assets_manifest.get("assets") or []:
        if isinstance(a, dict):
            _add_id(a.get("asset_id") or a.get("id"))

    for sm in assets_manifest.get("sfx_motifs") or []:
        if isinstance(sm, dict):
            _add_id(sm.get("asset_id"))
            _add_id(sm.get("motif_id"))
            if not sm.get("asset_id") and not sm.get("motif_id"):
                _add_id(sm.get("id"))

    for ln in structure_blueprint.get("timeline_context") or []:
        if isinstance(ln, dict):
            _add_id(ln.get("line_id") or ln.get("id"))

    for pk in structure_blueprint.get("highlight_peaks") or []:
        if isinstance(pk, dict):
            _add_id(pk.get("event_id") or pk.get("peak_id") or pk.get("id"))

    for rc in structure_blueprint.get("rehook_candidates") or []:
        if isinstance(rc, dict):
            _add_id(rc.get("event_id") or rc.get("candidate_id") or rc.get("id"))

    return valid


def _validate_evidence_list(
    ev_ids: Any,
    valid_ids: set[str],
    context_label: str,
    warnings: list[str],
    dangling_errors: list[str],
    *,
    warn_if_missing: bool = True,
) -> tuple[list[str], list[str]]:
    """Validate an evidence_ids field against canonical measured artifact IDs."""
    if ev_ids is None:
        if warn_if_missing:
            warnings.append(f"{context_label} 缺少 evidence_ids 引用。")
        return [], []
    if not isinstance(ev_ids, list):
        bad_repr = str(ev_ids).strip()
        if bad_repr:
            dangling_errors.append(f"{context_label}->{bad_repr}")
            warnings.append(f"{context_label} 的 evidence_ids 格式无效: {bad_repr}。")
            return [], [bad_repr]
        if warn_if_missing:
            warnings.append(f"{context_label} 缺少 evidence_ids 引用。")
        return [], []

    cleaned = [str(x).strip() for x in ev_ids if x is not None and str(x).strip()]
    if not cleaned:
        if warn_if_missing:
            warnings.append(f"{context_label} 缺少 evidence_ids 引用。")
        return [], []

    unknown = [x for x in cleaned if x not in valid_ids]
    if unknown:
        for bad_id in unknown:
            dangling_errors.append(f"{context_label}->{bad_id}")
        warnings.append(f"{context_label} 引用了未知 evidence_ids: {', '.join(unknown)}。")
    return cleaned, unknown


def _is_hook_filled(hook_t: Any) -> bool:
    if not isinstance(hook_t, dict):
        return False
    text_keys = (
        "hook_type",
        "formula_id",
        "mechanism",
        "verdict",
        "diagnosis",
        "visual_hook",
        "audio_hook",
        "content_hook",
        "retention_promise",
    )
    if any(str(hook_t.get(k) or "").strip() for k in text_keys):
        return True
    sb = hook_t.get("score_breakdown")
    if isinstance(sb, dict) and any(v is not None and str(v).strip() != "" for v in sb.values()):
        return True
    scores = hook_t.get("scores")
    if isinstance(scores, dict) and any(v is not None for v in scores.values()):
        return True
    return bool(hook_t.get("reviewed"))


def _is_ending_filled(end_t: Any) -> bool:
    if not isinstance(end_t, dict):
        return False
    if any(str(end_t.get(k) or "").strip() for k in ("ending_type", "cta_mechanism", "verdict", "diagnosis", "summary")):
        return True
    return bool(end_t.get("reviewed"))


def _is_rhythm_rules_filled(rr_t: Any) -> bool:
    if not isinstance(rr_t, dict):
        return False
    text_keys = (
        "fast_slow_alternation",
        "boundary_signal_summary",
        "rehook_interval_analysis",
        "music_usage_pattern",
        "speech_rate_changes",
    )
    if any(str(rr_t.get(k) or "").strip() for k in text_keys):
        return True
    if any(str(x).strip() for x in (rr_t.get("reusable_rules") or [])):
        return True
    return bool(rr_t.get("reviewed"))


def _is_production_notes_filled(pnotes_t: Any) -> bool:
    if not isinstance(pnotes_t, dict):
        return False
    if bool(pnotes_t.get("reviewed")):
        return True
    for k, v in pnotes_t.items():
        if k in ("source", "reviewed", "evidence_ids"):
            continue
        if isinstance(v, str) and v.strip():
            return True
        if isinstance(v, (list, dict)) and len(v) > 0:
            return True
    return False


def _enrich_segments_with_measured_stats(
    segments: list[dict[str, Any]],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
    duration_s: float,
) -> list[dict[str, Any]]:
    dur_total = max(0.1, duration_s)
    tracks = performance_timeline.get("rhythm_tracks_v2") or {}
    cuts = [_safe_float(c) for c in (tracks.get("cuts") or [])]
    pauses = [p for p in (tracks.get("pauses") or []) if isinstance(p, dict)]
    m_segs = list(tracks.get("music_segments") or [])
    asr_lines = [ln for ln in (structure_blueprint.get("timeline_context") or []) if isinstance(ln, dict)]

    enriched: list[dict[str, Any]] = []
    for idx, raw_seg in enumerate(segments, start=1):
        if not isinstance(raw_seg, dict):
            continue
        seg = dict(raw_seg)
        a = max(0.0, _safe_float(seg.get("start_s"), 0.0))
        b = min(dur_total, max(a, _safe_float(seg.get("end_s"), a)))
        span = max(0.1, b - a)
        span_min = span / 60.0
        share_pct = round(((b - a) / dur_total) * 100.0, 1)

        media_id_seg = str(structure_blueprint.get("media_id") or "")
        seg["index"] = idx
        if media_id_seg and not seg.get("segment_id"):
            seg["segment_id"] = scoped_id(media_id_seg, "seg", idx)
        seg["interval"] = make_interval(a, b)
        seg["start_s"] = round(a, 2)
        seg["end_s"] = round(b, 2)
        seg["duration_s"] = round(max(0.0, b - a), 1)
        seg["time_range"] = f"{format_mmss(a)}–{format_mmss(b)}"
        seg["share_pct"] = share_pct
        seg["share_label"] = f"{round(share_pct)}%" if share_pct >= 1.0 else f"{share_pct:.1f}%"

        if seg.get("cuts_per_min") is None:
            cut_cnt = sum(1 for c in cuts if a < c <= b)
            seg["cuts_per_min"] = round(cut_cnt / span_min, 1)
        if seg.get("chars_per_min") is None and asr_lines:
            chars = 0
            for ln in asr_lines:
                l_iv = _as_dict(ln.get("interval"))
                l0 = _safe_float(
                    ln.get("start_s") if ln.get("start_s") is not None else l_iv.get("start_s", ln.get("start")),
                    0.0,
                )
                l1 = _safe_float(
                    ln.get("end_s") if ln.get("end_s") is not None else l_iv.get("end_s", ln.get("end")),
                    l0,
                )
                mid = 0.5 * (l0 + l1)
                if a <= mid <= b:
                    chars += len("".join(str(ln.get("text") or "").split()))
            seg["chars_per_min"] = round(chars / span_min)
        if seg.get("music_ratio_pct") is None:
            m_ov = 0.0
            for ms in m_segs:
                if isinstance(ms, (list, tuple)) and len(ms) >= 2:
                    m_ov += max(0.0, min(b, _safe_float(ms[1])) - max(a, _safe_float(ms[0])))
            seg["music_ratio_pct"] = round((m_ov / span) * 100.0)
        if seg.get("leading_pause_s") is None:
            lead = [
                _safe_float(p.get("dur"))
                for p in pauses
                if a - 1.2 <= _safe_float(p.get("end") if p.get("end") is not None else p.get("t")) <= a + 0.6
            ]
            seg["leading_pause_s"] = round(max(lead), 2) if (idx > 1 and lead) else 0.0
        enriched.append(seg)
    return enriched


# ---------------------------------------------------------------------------
# Export 1: Write Complete Progressive-Disclosure Agent Blueprint Tree
# ---------------------------------------------------------------------------
def write_agent_blueprint(
    out_dir: Path,
    *,
    run_envelope: dict[str, Any],
    assets_manifest: dict[str, Any],
    performance_timeline: dict[str, Any],
    structure_blueprint: dict[str, Any],
    rea_breakdown: dict[str, Any],
    source_run_dir: Path | None = None,
    _preserved_shot_cards: dict[int, dict[str, Any]] | None = None,
    _validation_warnings: list[str] | None = None,
    _rel_base_dir: Path | None = None,
    _visual_sheets: dict[str, str | None] | None = None,
) -> dict[str, Path]:
    """Write the full `agent/` progressive-disclosure engineering tree and return written paths."""
    agent_dir = out_dir / "agent"
    shots_dir = agent_dir / "shots"
    agent_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)

    rel_base = _rel_base_dir or out_dir
    media_id = str(run_envelope.get("media_id") or make_media_id(str(run_envelope.get("run_id") or "run")))
    env_copy = dict(run_envelope)
    env_copy.setdefault("schema_version", SCHEMA_VERSION)
    env_copy["media_id"] = media_id
    visual_sheets = (
        dict(_visual_sheets)
        if _visual_sheets is not None
        else _detect_visual_sheets(rel_base, assets_manifest, source_run_dir)
    )

    # Canonical JSON payloads (carrying run_envelope for standalone apply_v2_review round-trips)
    assets_payload = dict(assets_manifest)
    assets_payload["schema_version"] = SCHEMA_VERSION
    assets_payload["generated_at"] = utc_now_iso()
    assets_payload["media_id"] = media_id
    assets_payload["run_envelope"] = env_copy

    perf_payload = dict(performance_timeline)
    perf_payload["schema_version"] = SCHEMA_VERSION
    perf_payload["generated_at"] = utc_now_iso()
    perf_payload["media_id"] = media_id
    perf_payload["run_envelope"] = env_copy

    struct_payload = dict(structure_blueprint)
    struct_payload["schema_version"] = SCHEMA_VERSION
    struct_payload["generated_at"] = utc_now_iso()
    struct_payload["media_id"] = media_id
    struct_payload["run_envelope"] = env_copy

    written: dict[str, Path] = {}
    file_tokens: dict[str, int] = {}

    # 1. Core JSONs
    for rel, payload in (
        ("agent/assets_manifest.json", assets_payload),
        ("agent/performance_timeline.json", perf_payload),
        ("agent/structure_blueprint.json", struct_payload),
    ):
        p = _write_json(out_dir / rel, payload)
        written[rel] = p
        file_tokens[rel] = _estimate_tokens(p.read_text(encoding="utf-8"))

    # 2. Per-shot exhaustive engineering cards (`agent/shots/shot_NNN.json`)
    shot_cards = _build_shot_cards(
        out_dir=rel_base,
        run_envelope=env_copy,
        assets_manifest=assets_payload,
        performance_timeline=perf_payload,
        structure_blueprint=struct_payload,
        rea_breakdown=rea_breakdown,
        source_run_dir=source_run_dir,
        preserved_cards=_preserved_shot_cards,
    )
    for card in shot_cards:
        rel = f"agent/shots/shot_{card['index']:03d}.json"
        p = _write_json(out_dir / rel, card)
        written[rel] = p
        file_tokens[rel] = _estimate_tokens(p.read_text(encoding="utf-8"))

    # 3. Unified Review Contract (`agent/review_contract.json`)
    contract = _build_review_contract(
        run_envelope=env_copy,
        assets_manifest=assets_payload,
        performance_timeline=perf_payload,
        structure_blueprint=struct_payload,
        shot_cards=shot_cards,
        visual_sheets=visual_sheets,
        validation_warnings=_validation_warnings,
    )
    rc_rel = "agent/review_contract.json"
    rc_path = _write_json(out_dir / rc_rel, contract)
    written[rc_rel] = rc_path
    file_tokens[rc_rel] = _estimate_tokens(rc_path.read_text(encoding="utf-8"))

    # 4. Three Dimension Markdown Reports
    md_01 = _render_01_assets_md(env_copy, assets_payload, visual_sheets)
    md_02 = _render_02_performance_md(env_copy, perf_payload, assets_payload)
    md_03 = _render_03_structure_md(env_copy, struct_payload)
    for rel, content in (
        ("agent/01_assets_and_provenance.md", md_01),
        ("agent/02_performance_motion_rhythm.md", md_02),
        ("agent/03_structure_hook_twist_ending.md", md_03),
    ):
        p = out_dir / rel
        p.write_text(content, encoding="utf-8")
        written[rel] = p
        file_tokens[rel] = _estimate_tokens(content)

    # 5. Progressive-Disclosure INDEX.md (written last with exact token counts)
    index_md = _render_index_md(
        run_envelope=env_copy,
        assets_manifest=assets_payload,
        performance_timeline=perf_payload,
        structure_blueprint=struct_payload,
        shot_cards=shot_cards,
        file_tokens=file_tokens,
        validation_warnings=list(_validation_warnings or []),
    )
    idx_rel = "agent/INDEX.md"
    idx_path = out_dir / idx_rel
    idx_path.write_text(index_md, encoding="utf-8")
    written[idx_rel] = idx_path

    return written


# ---------------------------------------------------------------------------
# Export 2: One-Pass Review Application & Dual-Output Refresh
# ---------------------------------------------------------------------------
def apply_v2_review(
    out_dir: Path,
    *,
    font_path: Path | None = None,
    strict_evidence: bool = True,
) -> dict[str, Any]:
    """Validate and atomically merge `agent/review_contract.json` into both `agent/` and `human/` outputs.

    When `strict_evidence=True` (default), ANY dangling `evidence_ids` across filled judgments
    raises `ValueError` BEFORE mutating any live file on disk. All regenerated outputs are staged
    in `out_dir / ".v2_review_stage"` first and atomically committed only after clean serialization.
    """
    out_dir = Path(out_dir)
    agent_dir = out_dir / "agent"
    contract_path = agent_dir / "review_contract.json"
    assets_path = agent_dir / "assets_manifest.json"
    perf_path = agent_dir / "performance_timeline.json"
    struct_path = agent_dir / "structure_blueprint.json"

    for req in (contract_path, assets_path, perf_path, struct_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required v2 agent blueprint artifact: {req}")

    contract = _read_json(contract_path)
    assets_manifest = _read_json(assets_path)
    performance_timeline = _read_json(perf_path)
    structure_blueprint = _read_json(struct_path)

    run_envelope = dict(
        structure_blueprint.get("run_envelope")
        or performance_timeline.get("run_envelope")
        or assets_manifest.get("run_envelope")
        or {
            "schema_version": SCHEMA_VERSION,
            "run_id": contract.get("run_id") or out_dir.name,
            "media_id": contract.get("media_id") or make_media_id(out_dir.name),
            "duration_s": _safe_float((performance_timeline.get("rhythm_tracks_v2") or {}).get("duration"), 1.0),
        }
    )

    # Preserve existing shot cards' media_refs & text cues before re-rendering
    preserved_cards: dict[int, dict[str, Any]] = {}
    shots_dir = agent_dir / "shots"
    if shots_dir.is_dir():
        for sp in sorted(shots_dir.glob("shot_*.json")):
            c_data = _read_json(sp)
            c_idx = int(_safe_float(c_data.get("index"), 0))
            if c_idx > 0:
                preserved_cards[c_idx] = c_data

    valid_ids = _collect_valid_evidence_ids(run_envelope, assets_manifest, performance_timeline, structure_blueprint)
    warnings: list[str] = []
    dangling_errors: list[str] = []
    any_judgment_filled = bool(contract.get("review_applied"))

    # 1. Merge Template Provenance Tasks (in-memory only until validation passes)
    tpl_by_id: dict[str, dict[str, Any]] = {}
    for tpl in assets_manifest.get("template_clusters") or []:
        if isinstance(tpl, dict):
            tid = str(tpl.get("asset_id") or tpl.get("id") or "")
            if tid:
                tpl_by_id[tid] = tpl
    asset_by_id: dict[str, dict[str, Any]] = {}
    for a in assets_manifest.get("assets") or []:
        if isinstance(a, dict):
            aid = str(a.get("asset_id") or a.get("id") or "")
            if aid:
                asset_by_id[aid] = a

    updated_templates = 0
    for task in contract.get("template_provenance_tasks") or []:
        if not isinstance(task, dict):
            continue
        aid = str(task.get("asset_id") or "").strip()
        c_alias = str(task.get("confirmed_alias") or "").strip()
        c_label = str(task.get("confirmed_production_label") or "").strip()
        c_src = str(task.get("source_status") or "").strip()
        c_rts = str(task.get("rights_status") or "").strip()
        c_guess = str(task.get("provenance_guess") or "").strip()
        c_rec = str(task.get("recreation_note") or "").strip()
        if not any((c_alias, c_label, c_src, c_rts, c_guess, c_rec)):
            continue
        ev_ids, unknown = _validate_evidence_list(
            task.get("evidence_ids"),
            valid_ids,
            f"template_provenance[{aid}]",
            warnings,
            dangling_errors,
        )
        target = tpl_by_id.get(aid)
        if target is not None:
            if c_alias:
                target["display_alias"] = c_alias
            if c_label:
                target["production_label"] = c_label
            if c_src:
                target["source_status"] = normalize_source_status(c_src)
            if c_rts:
                target["rights_status"] = normalize_rights_status(c_rts)
            if c_guess:
                target["provenance_guess"] = c_guess
            if c_rec:
                target["recreation_note"] = c_rec
                raw_refs = target.get("recreation_refs")
                if isinstance(raw_refs, dict):
                    refs_dict = dict(raw_refs)
                    refs_dict["note"] = c_rec
                    target["recreation_refs"] = refs_dict
                else:
                    refs = list(raw_refs or [])
                    if c_rec not in refs:
                        refs.insert(0, c_rec)
                    target["recreation_refs"] = refs
            target["evidence_ids"] = ev_ids
            if not unknown:
                target["review_source"] = "agent_judgment"
                updated_templates += 1
                any_judgment_filled = True
        if aid in asset_by_id:
            a_tgt = asset_by_id[aid]
            if c_alias:
                a_tgt["display_alias"] = c_alias
            if c_src:
                a_tgt["source_status"] = normalize_source_status(c_src)
            if c_rts:
                a_tgt["rights_status"] = normalize_rights_status(c_rts)
            if c_guess:
                a_tgt["provenance_guess"] = c_guess

    if updated_templates > 0:
        assets_manifest["review_applied"] = True

    # 2. Merge Uncertain Shot Tasks
    shot_by_id: dict[str, dict[str, Any]] = {}
    shot_by_idx: dict[int, dict[str, Any]] = {}
    for pos, sh in enumerate(performance_timeline.get("shot_performances") or [], start=1):
        if isinstance(sh, dict):
            idx = int(_safe_float(sh.get("index"), pos))
            sid = str(sh.get("shot_id") or sh.get("id") or f"shot_{idx:03d}")
            shot_by_id[sid] = sh
            shot_by_id[f"shot_{idx:03d}"] = sh
            shot_by_idx[idx] = sh

    updated_shots = 0
    for task in contract.get("uncertain_shot_tasks") or []:
        if not isinstance(task, dict):
            continue
        sid = str(task.get("shot_id") or "").strip()
        s_idx = int(_safe_float(task.get("index"), 0))
        c_lbl = str(task.get("confirmed_label") or "").strip()
        c_size = str(task.get("shot_size") or "").strip()
        c_tag = str(task.get("narrative_function_tag") or "").strip()
        c_note = str(task.get("notes") or "").strip()
        if not any((c_lbl, c_size, c_tag, c_note)):
            continue
        ev_ids, unknown = _validate_evidence_list(
            task.get("evidence_ids"),
            valid_ids,
            f"uncertain_shot[{sid or s_idx}]",
            warnings,
            dangling_errors,
        )
        target_sh = shot_by_id.get(sid) or shot_by_idx.get(s_idx)
        if target_sh is not None:
            if "signal_production_label" not in target_sh:
                target_sh["signal_production_label"] = target_sh.get("production_label")
            if c_lbl:
                target_sh["production_label"] = c_lbl
            if c_size:
                target_sh["shot_size"] = c_size
            if c_tag:
                target_sh["narrative_function_tag"] = c_tag
            if c_note:
                target_sh["review_notes"] = c_note
            target_sh["evidence_ids"] = ev_ids
            if not unknown:
                target_sh["production_source"] = "agent_judgment"
                updated_shots += 1
                any_judgment_filled = True

    # 3. Merge Structure Tasks (hook, skeleton, segments, rehooks, ending, rhythm_rules, production_notes, effect_library)
    st_tasks = _as_dict(contract.get("structure_tasks"))
    aj = dict(_extract_agent_judgment(structure_blueprint))
    dur_s = _safe_float(
        run_envelope.get("duration_s"),
        _safe_float((performance_timeline.get("rhythm_tracks_v2") or {}).get("duration"), 1.0),
    )

    # Hook
    hook_t = st_tasks.get("hook")
    if _is_hook_filled(hook_t):
        assert isinstance(hook_t, dict)
        ev_ids, unknown = _validate_evidence_list(
            hook_t.get("evidence_ids"),
            valid_ids,
            "structure_tasks.hook",
            warnings,
            dangling_errors,
        )
        hook_merged = dict(hook_t)
        hook_merged["source"] = "agent_judgment"
        hook_merged["evidence_ids"] = ev_ids
        hook_merged["reviewed"] = not bool(unknown)
        aj["hook_review"] = hook_merged
        oh_node = dict(_as_dict(structure_blueprint.get("opening_hook")))
        oh_node["agent_judgment"] = dict(hook_merged)
        structure_blueprint["opening_hook"] = oh_node
        if not unknown:
            any_judgment_filled = True
    elif isinstance(hook_t, dict) and hook_t.get("evidence_ids"):
        _validate_evidence_list(
            hook_t.get("evidence_ids"),
            valid_ids,
            "structure_tasks.hook",
            warnings,
            dangling_errors,
            warn_if_missing=False,
        )

    # Skeleton
    raw_skel = st_tasks.get("structure_skeleton")
    skel_ev_ids: list[str] = []
    if isinstance(raw_skel, dict):
        skel = str(raw_skel.get("value") or "").strip()
        if raw_skel.get("evidence_ids") is not None:
            skel_ev_ids, _ = _validate_evidence_list(
                raw_skel.get("evidence_ids"),
                valid_ids,
                "structure_tasks.structure_skeleton",
                warnings,
                dangling_errors,
                warn_if_missing=False,
            )
    else:
        skel = str(raw_skel or "").strip()
    if skel:
        aj["structure_skeleton"] = skel
        any_judgment_filled = True

    # Segments
    raw_segs = [dict(s) for s in (st_tasks.get("segments") or []) if isinstance(s, dict)]
    if raw_segs:
        for i_s, seg in enumerate(raw_segs, start=1):
            seg_ev, _ = _validate_evidence_list(
                seg.get("evidence_ids"),
                valid_ids,
                f"structure_tasks.segments[{i_s}]",
                warnings,
                dangling_errors,
            )
            seg["evidence_ids"] = seg_ev
        aj["segments"] = _enrich_segments_with_measured_stats(raw_segs, performance_timeline, structure_blueprint, dur_s)
        any_judgment_filled = True

    # Rehooks
    raw_rhs = [r for r in (st_tasks.get("rehooks") or []) if isinstance(r, dict)]
    if raw_rhs:
        cleaned_rhs: list[dict[str, Any]] = []
        for i_r, rh in enumerate(raw_rhs, start=1):
            rc = dict(rh)
            rh_ev, _ = _validate_evidence_list(
                rc.get("evidence_ids"),
                valid_ids,
                f"structure_tasks.rehooks[{i_r}]",
                warnings,
                dangling_errors,
            )
            rc["evidence_ids"] = rh_ev
            cleaned_rhs.append(rc)
        aj["rehooks"] = cleaned_rhs
        any_judgment_filled = True

    # Ending
    end_t = st_tasks.get("ending")
    if _is_ending_filled(end_t):
        assert isinstance(end_t, dict)
        ev_ids, unknown = _validate_evidence_list(
            end_t.get("evidence_ids"),
            valid_ids,
            "structure_tasks.ending",
            warnings,
            dangling_errors,
        )
        end_merged = dict(end_t)
        end_merged["source"] = "agent_judgment"
        end_merged["evidence_ids"] = ev_ids
        end_merged["reviewed"] = not bool(unknown)
        aj["ending_review"] = end_merged
        ef_node = dict(_as_dict(structure_blueprint.get("ending_forensics")))
        ef_node["agent_judgment"] = dict(end_merged)
        structure_blueprint["ending_forensics"] = ef_node
        if not unknown:
            any_judgment_filled = True
    elif isinstance(end_t, dict) and end_t.get("evidence_ids"):
        _validate_evidence_list(
            end_t.get("evidence_ids"),
            valid_ids,
            "structure_tasks.ending",
            warnings,
            dangling_errors,
            warn_if_missing=False,
        )

    # Rhythm rules
    rr_t = st_tasks.get("rhythm_rules")
    if _is_rhythm_rules_filled(rr_t):
        assert isinstance(rr_t, dict)
        rr_merged = dict(rr_t)
        ev_ids, unknown = _validate_evidence_list(
            rr_merged.get("evidence_ids"),
            valid_ids,
            "structure_tasks.rhythm_rules",
            warnings,
            dangling_errors,
        )
        rr_merged["source"] = "agent_judgment"
        rr_merged["evidence_ids"] = ev_ids
        rr_merged["reviewed"] = not bool(unknown)
        aj["rhythm_rules"] = rr_merged
        structure_blueprint["rhythm_rules"] = dict(rr_merged)
        if not unknown:
            any_judgment_filled = True
    elif isinstance(rr_t, dict) and rr_t.get("evidence_ids"):
        _validate_evidence_list(
            rr_t.get("evidence_ids"),
            valid_ids,
            "structure_tasks.rhythm_rules",
            warnings,
            dangling_errors,
            warn_if_missing=False,
        )

    # Production notes & Effect library
    raw_effects = [e for e in (st_tasks.get("effect_library") or []) if isinstance(e, dict)]
    pnotes_t = st_tasks.get("production_notes")
    if _is_production_notes_filled(pnotes_t):
        assert isinstance(pnotes_t, dict)
        pn_merged = dict(pnotes_t)
        pn_unknown: list[str] = []
        if "evidence_ids" in pn_merged and pn_merged.get("evidence_ids") is not None:
            pn_ev, pn_unknown = _validate_evidence_list(
                pn_merged.get("evidence_ids"),
                valid_ids,
                "structure_tasks.production_notes",
                warnings,
                dangling_errors,
                warn_if_missing=False,
            )
            pn_merged["evidence_ids"] = pn_ev
        # Only audit nested effect_library_entries if top-level effect_library is not superseding them
        if not raw_effects:
            nested_eff = pn_merged.get("effect_library_entries")
            if isinstance(nested_eff, list):
                for i_ne, ne in enumerate(nested_eff, start=1):
                    if isinstance(ne, dict) and ne.get("evidence_ids") is not None:
                        ne_ev, _ = _validate_evidence_list(
                            ne.get("evidence_ids"),
                            valid_ids,
                            f"structure_tasks.production_notes.effect_library_entries[{i_ne}]",
                            warnings,
                            dangling_errors,
                            warn_if_missing=False,
                        )
                        ne["evidence_ids"] = ne_ev
        pn_merged["source"] = "agent_judgment"
        pn_merged["reviewed"] = not bool(pn_unknown)
        aj["production_notes"] = pn_merged
        structure_blueprint["production_notes"] = dict(pn_merged)
        if not pn_unknown:
            any_judgment_filled = True
    elif isinstance(pnotes_t, dict) and pnotes_t.get("evidence_ids"):
        _validate_evidence_list(
            pnotes_t.get("evidence_ids"),
            valid_ids,
            "structure_tasks.production_notes",
            warnings,
            dangling_errors,
            warn_if_missing=False,
        )

    if raw_effects:
        cleaned_ef: list[dict[str, Any]] = []
        for i_e, ef in enumerate(raw_effects, start=1):
            ec = dict(ef)
            ef_ev, _ = _validate_evidence_list(
                ec.get("evidence_ids"),
                valid_ids,
                f"structure_tasks.effect_library[{i_e}]",
                warnings,
                dangling_errors,
            )
            ec["evidence_ids"] = ef_ev
            cleaned_ef.append(ec)
        aj["effect_library"] = cleaned_ef
        pn = dict(aj.get("production_notes") or {})
        pn["effect_library_entries"] = cleaned_ef
        aj["production_notes"] = pn
        structure_blueprint["production_notes"] = dict(pn)
        any_judgment_filled = True

    # STRICT EVIDENCE GATE: Abort BEFORE mutating any file on disk if dangling IDs were found!
    if strict_evidence and dangling_errors:
        preview = "; ".join(dangling_errors[:12])
        extra = f" (+{len(dangling_errors) - 12} more)" if len(dangling_errors) > 12 else ""
        raise ValueError(
            f"apply_v2_review rejected {len(dangling_errors)} dangling evidence_id(s) "
            f"before mutating any files: {preview}{extra}"
        )

    aj["review_applied"] = any_judgment_filled
    aj["validation_warnings"] = warnings
    structure_blueprint["agent_judgment"] = aj
    # Sync top-level segments/rehooks/skeleton for v2_validator & structure_engine compatibility
    if aj.get("segments"):
        structure_blueprint["segments"] = list(aj["segments"])
    if aj.get("rehooks"):
        media_id_rh = str(run_envelope.get("media_id") or "")
        synced_rh: list[dict[str, Any]] = []
        for i_r, r_item in enumerate(aj["rehooks"], start=1):
            rc = dict(r_item)
            if media_id_rh and not rc.get("rehook_id"):
                rc["rehook_id"] = scoped_id(media_id_rh, "rehook", i_r)
            synced_rh.append(rc)
        aj["rehooks"] = synced_rh
        structure_blueprint["rehooks"] = synced_rh
    if aj.get("structure_skeleton"):
        skel_obj: dict[str, Any] = {
            "source": "agent_judgment",
            "reviewed": True,
            "value": str(aj["structure_skeleton"]),
        }
        if skel_ev_ids:
            skel_obj["evidence_ids"] = skel_ev_ids
        structure_blueprint["structure_skeleton"] = skel_obj

    # Compute visual sheets against live out_dir (preserving previous sheet refs if source_run_dir is absent)
    live_sheets = _detect_visual_sheets(out_dir, assets_manifest, source_run_dir=None)
    prev_sheets = _as_dict(contract.get("visual_sheets"))
    for sk in ("unique_assets_sheet", "storyboard_clean"):
        if not live_sheets.get(sk) and prev_sheets.get(sk):
            live_sheets[sk] = str(prev_sheets[sk])

    # 4 & 5. Stage all regenerated `agent/` and `human/` writes into a sibling temp dir first
    stage_dir = out_dir / ".v2_review_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    live_agent_files: dict[str, Path] = {}
    live_human_files: dict[str, Path] = {}
    try:
        staged_agent = write_agent_blueprint(
            stage_dir,
            run_envelope=run_envelope,
            assets_manifest=assets_manifest,
            performance_timeline=performance_timeline,
            structure_blueprint=structure_blueprint,
            rea_breakdown={},
            source_run_dir=None,
            _preserved_shot_cards=preserved_cards,
            _validation_warnings=warnings,
            _rel_base_dir=out_dir,
            _visual_sheets=live_sheets,
        )
        staged_human = render_human_atlas(
            stage_dir,
            run_envelope=run_envelope,
            assets_manifest=assets_manifest,
            performance_timeline=performance_timeline,
            structure_blueprint=structure_blueprint,
            font_path=font_path,
        )

        # Verify every staged file serialized cleanly before touching live files
        for sp in (*staged_agent.values(), *staged_human.values()):
            if not sp.is_file() or sp.stat().st_size == 0:
                raise RuntimeError(f"Staged v2 review output missing or empty: {sp}")

        # Atomically replace live files (preserving non-regenerated files like agent/unique_assets_sheet.jpg)
        staged_shot_names: set[str] = set()
        for rel, src_path in staged_agent.items():
            dst_path = out_dir / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            src_path.replace(dst_path)
            live_agent_files[rel] = dst_path
            if rel.startswith("agent/shots/"):
                staged_shot_names.add(dst_path.name)

        live_shots_dir = out_dir / "agent" / "shots"
        if live_shots_dir.is_dir():
            for old_shot in live_shots_dir.glob("shot_*.json"):
                if old_shot.name not in staged_shot_names:
                    old_shot.unlink()

        for name, src_path in staged_human.items():
            dst_path = out_dir / "human" / name
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            src_path.replace(dst_path)
            live_human_files[name] = dst_path
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "review_applied": any_judgment_filled,
        "warnings": warnings,
        "updated_templates": updated_templates,
        "updated_shots": updated_shots,
        "segments_count": len(aj.get("segments") or []),
        "rehooks_count": len(aj.get("rehooks") or []),
        "effect_library_count": len(aj.get("effect_library") or []),
        "agent_files": {k: str(v) for k, v in live_agent_files.items()},
        "human_files": {k: str(v) for k, v in live_human_files.items()},
    }
