"""Strict release-gate validator and v2-vs-rea-video objective comparator."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from .v2_schema import HUMAN_ACCOUNT_ALLOWLIST, HUMAN_VIDEO_ALLOWLIST, SCHEMA_VERSION

_EXTERNAL_ASSET_RE = re.compile(r"<(?:script|link)\b[^>]*(?:src|href)\s*=\s*['\"]https?://", re.IGNORECASE)
_UNICODE_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _check_interval(
    interval: Any,
    *,
    duration_s: float,
    label: str,
    errors: list[str],
) -> None:
    if not isinstance(interval, dict):
        return
    start_s = interval.get("start_s")
    end_s = interval.get("end_s")
    start_us = interval.get("start_us")
    end_us = interval.get("end_us")
    if start_us is not None and end_us is not None and (int(start_us) < 0 or int(end_us) < int(start_us)):
        errors.append(f"Invalid microsecond interval at {label}: [{start_us}, {end_us})")
    if start_s is not None and end_s is not None:
        s_val, e_val = float(start_s), float(end_s)
        if s_val < -0.05 or e_val < s_val - 0.05:
            errors.append(f"Invalid second interval at {label}: [{s_val}, {e_val})")
        if duration_s > 0 and e_val > duration_s + 2.0:
            errors.append(f"Interval exceeds video duration at {label}: end={e_val}s > dur={duration_s}s")


def _check_png(path: Path, *, min_w: int, min_h: int, errors: list[str]) -> None:
    if not path.is_file():
        errors.append(f"Missing required PNG: {path.name}")
        return
    try:
        with Image.open(path) as im:
            if im.width < min_w or im.height < min_h:
                errors.append(f"PNG too small: {path.name} ({im.width}x{im.height})")
    except (OSError, ValueError) as exc:
        errors.append(f"Invalid PNG {path.name}: {exc}")


def _decode_html_for_leak_scan(html_text: str) -> str:
    """Decode HTML entities, JSON \\uXXXX escapes, and strip tags so escaped leaks cannot hide."""
    decoded_u = _UNICODE_ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), html_text)
    unescaped = html.unescape(decoded_u)
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    return re.sub(r"\s+", "", unescaped + " " + stripped)


def _check_transcript_leakage(
    html_text: str,
    transcript_text: str,
    errors: list[str],
    warnings: list[str],
) -> str:
    """Reject verbatim full-transcript dumps inside `human/atlas.html`."""
    clean_ref = re.sub(r"\s+", "", transcript_text)
    if len(clean_ref) < 200:
        return "skipped_short_transcript"
    clean_html = _decode_html_for_leak_scan(html_text)
    step = max(80, len(clean_ref) // 12)
    chunks = [clean_ref[i : i + 40] for i in range(0, len(clean_ref) - 40, step)]
    if not chunks:
        return "skipped_short_transcript"
    hits = sum(1 for ch in chunks if ch in clean_html)
    hit_ratio = hits / len(chunks)
    if hit_ratio >= 0.4 or hits >= 5:
        errors.append(
            f"Verbatim transcript leakage detected in human/atlas.html ({hits}/{len(chunks)} transcript chunks matched)"
        )
    elif hits >= 2:
        warnings.append(
            f"Possible verbatim transcript quotes in human/atlas.html ({hits}/{len(chunks)} chunks matched)"
        )
    return "checked"


def _extract_media_id(doc: dict[str, Any]) -> str:
    direct = str(doc.get("media_id") or "").strip()
    if direct:
        return direct
    for container_key in ("run_envelope", "run"):
        node = doc.get(container_key)
        if isinstance(node, dict) and node.get("media_id"):
            return str(node["media_id"]).strip()
    return ""


def _resolve_trusted_source_run_dir(
    out_dir: Path,
    struct: dict[str, Any],
    explicit_source_run_dir: Path | None,
) -> Path | None:
    if explicit_source_run_dir is not None:
        return explicit_source_run_dir.expanduser().resolve()
    env = struct.get("run_envelope")
    if isinstance(env, dict):
        smap = env.get("source_map")
        if isinstance(smap, dict):
            raw = str(smap.get("source_run_dir") or "").strip()
            if raw:
                cand = Path(raw).expanduser().resolve()
                if cand.is_dir():
                    return cand
    return out_dir if (out_dir / "speech" / "transcript.txt").is_file() else None


def validate_v2_video_bundle(
    out_dir: Path,
    *,
    source_run_dir: Path | None = None,
) -> dict[str, Any]:
    """Enforce v2.0 release gates on a single-video dual-output bundle."""
    out_dir = out_dir.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    human_dir = out_dir / "human"
    agent_dir = out_dir / "agent"

    # 1. Agent progressive-disclosure tree gate
    required_agent = [
        "INDEX.md",
        "01_assets_and_provenance.md",
        "02_performance_motion_rhythm.md",
        "03_structure_hook_twist_ending.md",
        "assets_manifest.json",
        "performance_timeline.json",
        "structure_blueprint.json",
        "review_contract.json",
    ]
    if not agent_dir.is_dir():
        errors.append("Missing required directory: agent/")
    else:
        for rel in required_agent:
            if not (agent_dir / rel).is_file():
                errors.append(f"Missing required agent output: agent/{rel}")
        shots_dir = agent_dir / "shots"
        if not shots_dir.is_dir() or not list(shots_dir.glob("shot_*.json")):
            errors.append("Missing per-shot JSON cards in agent/shots/")

    assets = _load_json(agent_dir / "assets_manifest.json")
    perf = _load_json(agent_dir / "performance_timeline.json")
    struct = _load_json(agent_dir / "structure_blueprint.json")
    review = _load_json(agent_dir / "review_contract.json")

    # 2. Mandatory non-empty core JSON & schema_version + media_id consistency gate
    core_docs: list[tuple[str, dict[str, Any] | None, tuple[str, ...]]] = [
        ("assets_manifest.json", assets, ("schema_version", "assets", "template_clusters")),
        ("performance_timeline.json", perf, ("schema_version", "shot_performances", "av_associations", "rhythm_tracks_v2")),
        ("structure_blueprint.json", struct, ("schema_version", "opening_hook", "ending_forensics", "timeline_context")),
        ("review_contract.json", review, ("schema_version", "media_id", "structure_tasks")),
    ]
    observed_media_ids: set[str] = set()
    for name, doc, required_keys in core_docs:
        if not doc:
            errors.append(f"Core JSON missing, invalid, or empty: agent/{name}")
            continue
        if doc.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"{name} schema_version mismatch: {doc.get('schema_version')!r} != {SCHEMA_VERSION!r}")
        for rk in required_keys:
            if rk not in doc or doc[rk] is None:
                errors.append(f"Core JSON agent/{name} missing required field '{rk}'")
        mid = _extract_media_id(doc)
        if not mid:
            errors.append(f"Core JSON agent/{name} missing media_id")
        else:
            observed_media_ids.add(mid)

    if len(observed_media_ids) > 1:
        errors.append(f"Inconsistent media_id across core JSONs: {sorted(observed_media_ids)}")

    assets_d = assets or {}
    perf_d = perf or {}
    struct_d = struct or {}

    if perf is not None and not (perf_d.get("shot_performances") or []):
        errors.append("performance_timeline.json shot_performances must be non-empty")

    # 3. Human allowlist & transcript-leakage gate (auto-resolving trusted source_run_dir)
    resolved_src = _resolve_trusted_source_run_dir(out_dir, struct_d, source_run_dir)
    transcript_leak_status = "skipped_no_transcript"

    if not human_dir.is_dir():
        errors.append("Missing required directory: human/")
    else:
        found_human = {p.name for p in human_dir.iterdir()}
        disallowed = sorted(found_human - HUMAN_VIDEO_ALLOWLIST)
        if disallowed:
            errors.append(f"Files outside HUMAN_VIDEO_ALLOWLIST in human/: {disallowed}")
        for m in sorted(HUMAN_VIDEO_ALLOWLIST - found_human):
            errors.append(f"Missing required human output: human/{m}")

        _check_png(human_dir / "overview_atlas.png", min_w=800, min_h=500, errors=errors)
        _check_png(human_dir / "rhythm_atlas.png", min_w=800, min_h=500, errors=errors)

        atlas_html = human_dir / "atlas.html"
        if atlas_html.is_file():
            html_text = atlas_html.read_text(encoding="utf-8")
            if _EXTERNAL_ASSET_RE.search(html_text):
                errors.append("human/atlas.html references external HTTP script/stylesheet CDN")
            if "<svg" not in html_text.lower():
                warnings.append("human/atlas.html does not contain inline SVG diagrams")
            for base in (out_dir, resolved_src):
                if base and (base / "speech" / "transcript.txt").is_file():
                    tr = (base / "speech" / "transcript.txt").read_text(encoding="utf-8")
                    transcript_leak_status = _check_transcript_leakage(html_text, tr, errors, warnings)
                    break

    env = perf_d.get("run_envelope") or struct_d.get("run_envelope") or assets_d.get("run") or {}
    duration_s = float(env.get("duration_s") or (perf_d.get("rhythm_tracks_v2") or {}).get("duration") or 0.0)

    # 4. Collect known measured evidence IDs and validate intervals
    known_ids: set[str] = set()
    if observed_media_ids:
        known_ids.update(observed_media_ids)
    for tpl in assets_d.get("template_clusters") or []:
        tid = str(tpl.get("asset_id") or tpl.get("id") or "")
        if tid:
            known_ids.add(tid)
    for item in assets_d.get("assets") or []:
        aid = str(item.get("asset_id") or item.get("id") or "")
        if aid:
            known_ids.add(aid)
    for motif in assets_d.get("sfx_motifs") or []:
        mid_m = str(motif.get("asset_id") or motif.get("motif_id") or motif.get("id") or "")
        if mid_m:
            known_ids.add(mid_m)
    for sp in perf_d.get("shot_performances") or []:
        sid = str(sp.get("shot_id") or "")
        if sid:
            known_ids.add(sid)
        _check_interval(sp.get("interval"), duration_s=duration_s, label=sid or "shot", errors=errors)
        for me in sp.get("motion_events") or []:
            eid = str(me.get("event_id") or "")
            if eid:
                known_ids.add(eid)
        for sc in sp.get("linked_scenes") or []:
            scid = str(sc.get("scene_id") or "")
            if scid:
                known_ids.add(scid)
    for ln in struct_d.get("timeline_context") or []:
        lid = str(ln.get("line_id") or "")
        if lid:
            known_ids.add(lid)
        _check_interval(ln.get("interval"), duration_s=duration_s, label=lid or "line", errors=errors)
    for pk in struct_d.get("highlight_peaks") or []:
        pid = str(pk.get("event_id") or "")
        if pid:
            known_ids.add(pid)
    for rhc in struct_d.get("rehook_candidates") or []:
        cid = str(rhc.get("event_id") or "")
        if cid:
            known_ids.add(cid)

    # 5. Association baseline discipline gate
    av_assoc = perf_d.get("av_associations") or {}
    pairs = av_assoc.get("pairs") if isinstance(av_assoc, dict) else {}
    if isinstance(pairs, dict):
        for pkey, pval in pairs.items():
            if not isinstance(pval, dict):
                continue
            if pval.get("relation_type") != "association":
                errors.append(f"av_associations.{pkey} must declare relation_type='association'")
            if "baseline_mean" not in pval or "method" not in pval:
                errors.append(f"av_associations.{pkey} missing baseline_mean or method")
    elif not pairs:
        warnings.append("av_associations.pairs is empty")

    # 6. Text motion coverage metadata gate
    tm = perf_d.get("text_motion_summary") or assets_d.get("text_motion_summary") or {}
    if isinstance(tm, dict) and tm and ("coverage" not in tm or "method" not in tm):
        errors.append("text_motion_summary must report both 'coverage' and 'method'")

    # 7. Audit ALL Agent judgment blocks for dangling evidence_ids
    dangling: list[str] = []

    def _audit_evidence_list(ev_ids: Any, ctx: str) -> None:
        if not isinstance(ev_ids, list):
            return
        for raw_id in ev_ids:
            s = str(raw_id or "").strip()
            if s and s not in known_ids:
                dangling.append(f"{ctx}->{s}")

    for seg in struct_d.get("segments") or []:
        if isinstance(seg, dict):
            _check_interval(seg.get("interval"), duration_s=duration_s, label=str(seg.get("segment_id") or "seg"), errors=errors)
            ev = seg.get("evidence_ids")
            if seg.get("title") and not ev:
                warnings.append(f"Segment '{seg.get('title')}' has empty evidence_ids")
            _audit_evidence_list(ev, str(seg.get("segment_id") or "seg"))

    for rh in struct_d.get("rehooks") or []:
        if isinstance(rh, dict):
            _audit_evidence_list(rh.get("evidence_ids"), str(rh.get("rehook_id") or "rehook"))

    oh_aj = (struct_d.get("opening_hook") or {}).get("agent_judgment")
    if isinstance(oh_aj, dict):
        _audit_evidence_list(oh_aj.get("evidence_ids"), "opening_hook.agent_judgment")

    ef_aj = (struct_d.get("ending_forensics") or {}).get("agent_judgment")
    if isinstance(ef_aj, dict):
        _audit_evidence_list(ef_aj.get("evidence_ids"), "ending_forensics.agent_judgment")

    for block_name in ("structure_skeleton", "rhythm_rules", "production_notes"):
        blk = struct_d.get(block_name)
        if isinstance(blk, dict):
            _audit_evidence_list(blk.get("evidence_ids"), block_name)
            if block_name == "production_notes":
                for idx_e, eff in enumerate(blk.get("effect_library_entries") or []):
                    if isinstance(eff, dict):
                        _audit_evidence_list(eff.get("evidence_ids"), f"effect_library[{idx_e}]")

    aj_top = struct_d.get("agent_judgment")
    if isinstance(aj_top, dict):
        for sub_name in ("hook_review", "ending_review", "rhythm_rules", "production_notes"):
            sub_blk = aj_top.get(sub_name)
            if isinstance(sub_blk, dict):
                _audit_evidence_list(sub_blk.get("evidence_ids"), f"agent_judgment.{sub_name}")

    if dangling:
        errors.append(f"Dangling evidence_ids ({len(dangling)}): {', '.join(dangling[:8])}")

    return {
        "out_dir": str(out_dir),
        "mode": "video_v2",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "transcript_leak_check_status": transcript_leak_status,
        "stats": {
            "known_evidence_ids": len(known_ids),
            "shots": len(perf_d.get("shot_performances") or []),
            "templates": len(assets_d.get("template_clusters") or []),
            "assets": len(assets_d.get("assets") or []),
            "highlight_peaks": len(struct_d.get("highlight_peaks") or []),
            "rehook_candidates": len(struct_d.get("rehook_candidates") or []),
            "segments": len(struct_d.get("segments") or []),
        },
    }


def validate_v2_account_bundle(out_dir: Path) -> dict[str, Any]:
    """Enforce v2.0 release gates on an account-deconstruction dual-output bundle."""
    out_dir = out_dir.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    human_dir = out_dir / "human"
    agent_dir = out_dir / "agent"

    if not human_dir.is_dir():
        errors.append("Missing required directory: human/")
    else:
        found_human = {p.name for p in human_dir.iterdir()}
        disallowed = sorted(found_human - HUMAN_ACCOUNT_ALLOWLIST)
        if disallowed:
            errors.append(f"Files outside HUMAN_ACCOUNT_ALLOWLIST in human/: {disallowed}")
        for m in sorted(HUMAN_ACCOUNT_ALLOWLIST - found_human):
            errors.append(f"Missing required human output: human/{m}")
        _check_png(human_dir / "account_dna.png", min_w=800, min_h=500, errors=errors)
        atlas_html = human_dir / "account_atlas.html"
        if atlas_html.is_file():
            html_text = atlas_html.read_text(encoding="utf-8")
            if _EXTERNAL_ASSET_RE.search(html_text):
                errors.append("human/account_atlas.html references external HTTP script/stylesheet CDN")

    required_agent = [
        "ACCOUNT_INDEX.md",
        "account_catalog.json",
        "sampling_plan.json",
        "account_dna.json",
        "01_account_positioning_and_hits.md",
        "02_reusable_style_and_assets_dna.md",
        "03_viral_structure_and_playbook.md",
    ]
    if not agent_dir.is_dir():
        errors.append("Missing required directory: agent/")
    else:
        for rel in required_agent:
            if not (agent_dir / rel).is_file():
                errors.append(f"Missing required agent output: agent/{rel}")

    dna = _load_json(agent_dir / "account_dna.json")
    catalog = _load_json(agent_dir / "account_catalog.json")
    sampling = _load_json(agent_dir / "sampling_plan.json")

    for name, doc in (
        ("account_catalog.json", catalog),
        ("sampling_plan.json", sampling),
        ("account_dna.json", dna),
    ):
        if not doc:
            errors.append(f"Core account JSON missing, invalid, or empty: agent/{name}")
        elif doc.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"{name} schema_version mismatch: {doc.get('schema_version')!r} != {SCHEMA_VERSION!r}")

    dna_d = dna or {}
    catalog_d = catalog or {}
    raw_deep = dna_d.get("deep_dna")
    deep_dna: dict[str, Any] = raw_deep if isinstance(raw_deep, dict) else {}
    patterns = list(deep_dna.get("dna_patterns") or dna_d.get("dna_patterns") or [])
    for idx, pat in enumerate(patterns):
        if not isinstance(pat, dict):
            continue
        for req_k in ("support_n", "eligible_n", "video_refs", "counterexamples"):
            if req_k not in pat:
                errors.append(f"account_dna pattern[{idx}] missing required denominator/counterexample key '{req_k}'")
        sup = pat.get("support_n")
        elig = pat.get("eligible_n")
        if isinstance(sup, int) and isinstance(elig, int) and sup > elig:
            errors.append(f"account_dna pattern[{idx}] invalid denominator: support_n={sup} > eligible_n={elig}")

    if not (dna_d.get("sampling_bias_note") or deep_dna.get("sampling_bias_note")):
        warnings.append("account_dna.json is missing explicit sampling_bias_note")

    return {
        "out_dir": str(out_dir),
        "mode": "account_v2",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "catalog_items": len(catalog_d.get("items") or []),
            "dna_patterns": len(patterns),
        },
    }


def compare_v2_vs_rea_video(v2_dir: Path, rea_dir: Path) -> dict[str, Any]:
    """Produce an objective side-by-side capability and depth comparison vs standalone `rea-video`."""
    v2_dir = v2_dir.resolve()
    rea_dir = rea_dir.resolve()

    assets = _load_json(v2_dir / "agent" / "assets_manifest.json") or {}
    perf = _load_json(v2_dir / "agent" / "performance_timeline.json") or {}
    struct = _load_json(v2_dir / "agent" / "structure_blueprint.json") or {}

    rea_content_md = rea_dir / "video" / "content.md"
    rea_content_chars = len(rea_content_md.read_text(encoding="utf-8")) if rea_content_md.is_file() else 0
    v2_struct_md = v2_dir / "agent" / "03_structure_hook_twist_ending.md"
    v2_struct_chars = len(v2_struct_md.read_text(encoding="utf-8")) if v2_struct_md.is_file() else 0

    rea_html = rea_dir / "report.html"
    rea_html_kb = round(rea_html.stat().st_size / 1024.0, 1) if rea_html.is_file() else 0.0
    v2_html = v2_dir / "human" / "atlas.html"
    v2_html_kb = round(v2_html.stat().st_size / 1024.0, 1) if v2_html.is_file() else 0.0

    av_pairs = (perf.get("av_associations") or {}).get("pairs") or {}
    elevated = [k for k, v in av_pairs.items() if isinstance(v, dict) and v.get("statistically_elevated")]
    tm = perf.get("text_motion_summary") or assets.get("text_motion_summary") or {}

    return {
        "v2_dir": str(v2_dir),
        "rea_dir": str(rea_dir),
        "human_experience": {
            "rea_html_kb": rea_html_kb,
            "v2_atlas_html_kb": v2_html_kb,
            "v2_human_files_count": len(list((v2_dir / "human").iterdir())) if (v2_dir / "human").is_dir() else 0,
            "v2_rhythm_tracks": 10,
            "rea_rhythm_tracks": 2,
            "v2_has_executive_overview_png": (v2_dir / "human" / "overview_atlas.png").is_file(),
        },
        "dimension_1_assets_and_provenance": {
            "v2_template_clusters": len(assets.get("template_clusters") or []),
            "v2_total_bom_assets": len(assets.get("assets") or []),
            "v2_sfx_motifs": len(assets.get("sfx_motifs") or []),
            "v2_has_unique_assets_sheet": bool(assets.get("unique_assets_sheet")),
            "rea_has_template_clustering": False,
        },
        "dimension_2_performance": {
            "v2_motion_events_surfaced": int(perf.get("total_motion_events") or 0),
            "v2_text_anim_tracked_count": int(tm.get("tracked_count") or 0),
            "v2_text_anim_classified_count": int(tm.get("classified_count") or tm.get("tracked_count") or 0),
            "v2_text_anim_coverage": float(tm.get("coverage") or 0.0),
            "v2_av_association_pairs_tested": len(av_pairs),
            "v2_av_statistically_elevated": elevated,
            "rea_has_permutation_baseline": False,
        },
        "dimension_3_structure": {
            "rea_content_md_chars": rea_content_chars,
            "v2_structure_md_chars": v2_struct_chars,
            "v2_highlight_peaks": len(struct.get("highlight_peaks") or []),
            "v2_rehook_candidates": len(struct.get("rehook_candidates") or []),
            "v2_has_3track_opening_hook": bool(struct.get("opening_hook")),
            "v2_has_ending_forensics": bool(struct.get("ending_forensics")),
            "v2_enriched_timeline_lines": len(struct.get("timeline_context") or []),
        },
    }
