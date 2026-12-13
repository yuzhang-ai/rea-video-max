"""One-click non-destructive release packager (`rea-studio release-pack`).

Bundles final rendered MP4, multi-ratio covers, verbatim spoken script derived
from `timeline.json`, Bilibili chapter text (strictly capped <=18 chars and
>=5s spacing), optional CC-BY / third-party asset attributions from a visual
asset `manifest.json`, and publishing copy into a clean standalone delivery
directory without ever modifying source masters.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


def format_mmss(seconds: float) -> str:
    """Format rounded seconds as `MM:SS`."""
    total = max(0, round(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def truncate_chapter_title(title: str, max_chars: int = 18) -> str:
    """Keep chapter title strictly within Bilibili's progress-bar safe limit."""
    clean = " ".join(title.strip().split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(1, max_chars - 1)].rstrip("，。、：: ") + "…"


def build_bilibili_chapters(
    timeline: dict[str, Any],
    *,
    shot_titles: dict[str, str] | None = None,
    max_chars: int = 18,
    min_gap_s: float = 5.0,
) -> dict[str, Any]:
    """Generate Bilibili Chapter Editor ready lines from timeline `shots` and `lines`.

    Ensures strictly ascending timestamps, minimum spacing >= `min_gap_s`
    (skipping sub-shots closer than `min_gap_s` unless explicit `shot_titles`
    map selects specific shots), and title length <= `max_chars`.
    """
    fps = float(timeline.get("fps") or 30.0)
    shots = list(timeline.get("shots") or [])
    lines_by_shot: dict[str, list[dict[str, Any]]] = {}
    for ln in timeline.get("lines") or []:
        lines_by_shot.setdefault(str(ln.get("shot") or ""), []).append(ln)

    entries: list[dict[str, Any]] = []
    skipped: list[str] = []
    last_sec: int | None = None

    for sh in shots:
        sid = str(sh.get("shot") or "")
        if shot_titles is not None and sid not in shot_titles:
            continue
        raw_sec = float(sh.get("startFrame", 0)) / fps
        sec_int = round(raw_sec)
        if last_sec is not None and (sec_int - last_sec) < min_gap_s:
            skipped.append(sid)
            continue
        if shot_titles and sid in shot_titles:
            raw_title = shot_titles[sid]
        else:
            first_sub = str((lines_by_shot.get(sid) or [{}])[0].get("sub") or f"镜头 {sid}")
            raw_title = first_sub.strip("。？！，；：")
        short_title = truncate_chapter_title(raw_title, max_chars=max_chars)
        ts = format_mmss(sec_int)
        entries.append(
            {
                "shot": sid,
                "start_s": round(raw_sec, 3),
                "timestamp": ts,
                "title": short_title,
                "char_len": len(short_title),
                "line": f"{ts} {short_title}",
            }
        )
        last_sec = sec_int

    return {
        "max_chars": max_chars,
        "min_gap_s": min_gap_s,
        "count": len(entries),
        "skipped_too_close": skipped,
        "entries": entries,
        "editor_text": "\n".join(e["line"] for e in entries),
    }


def export_spoken_script(timeline: dict[str, Any], out_path: Path, title: str = "") -> Path:
    """Export clean shot-grouped verbatim spoken script from `timeline.json`."""
    fps = float(timeline.get("fps") or 30.0)
    total_s = float(timeline.get("totalSeconds") or 0.0)
    lines = list(timeline.get("lines") or [])
    header = title or f"定稿口播全稿（{format_mmss(total_s)} / {len(lines)} 句）"
    buf = [f"# {header}", ""]
    cur_shot: str | None = None
    for ln in lines:
        sid = str(ln.get("shot") or "")
        if sid != cur_shot:
            cur_shot = sid
            sec = float(ln.get("startFrame", 0)) / fps
            buf.append(f"\n[{sid} · {format_mmss(sec)}]")
        idx = int(ln.get("i", 0))
        buf.append(f"{idx:02d}. {ln.get('sub', '')}")
    out_path.write_text("\n".join(buf).strip() + "\n", encoding="utf-8")
    return out_path


def collect_asset_attributions(
    manifest_path: str | Path,
    *,
    used_asset_ids: list[str] | None = None,
) -> list[dict[str, str]]:
    """Collect mandatory attribution credits (e.g. CC BY) from a visual asset `manifest.json`."""
    mp = Path(manifest_path).expanduser().resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"Asset manifest not found: {mp}")
    data = json.loads(mp.read_text(encoding="utf-8"))
    assets = list(data.get("assets") or [])
    wanted = set(used_asset_ids) if used_asset_ids else None

    credits: list[dict[str, str]] = []
    for item in assets:
        aid = str(item.get("id") or "")
        if wanted is not None and aid not in wanted:
            continue
        lic = str(item.get("license") or "")
        lic_upper = lic.upper()
        needs_credit = bool(item.get("requires_attribution")) or (
            ("CC BY" in lic_upper or "CC-BY" in lic_upper) and "CC0" not in lic_upper
        )
        if not needs_credit:
            continue
        credit_line = str(item.get("attribution_text") or "").strip()
        if not credit_line:
            origin = str(item.get("generator_or_origin") or "").strip()
            name = str(item.get("name") or aid).strip()
            credit_line = f"{name} — {lic}" + (f" ({origin})" if origin else "")
        credits.append(
            {
                "id": aid,
                "license": lic,
                "credit": credit_line,
            }
        )
    return credits


def package_release(
    video_path: str | Path,
    timeline_path: str | Path,
    out_dir: str | Path,
    *,
    covers_dir: str | Path | None = None,
    publish_md: str | Path | None = None,
    chapter_titles_json: str | Path | None = None,
    asset_manifest: str | Path | None = None,
    used_asset_ids: list[str] | None = None,
    max_chapter_chars: int = 18,
    min_chapter_gap_s: float = 5.0,
) -> dict[str, Any]:
    """Copy final video, covers, publish copy, spoken script, chapters, and attributions into `out_dir`."""
    src_video = Path(video_path).expanduser().resolve()
    src_tl = Path(timeline_path).expanduser().resolve()
    dst_dir = Path(out_dir).expanduser().resolve()
    if not src_video.is_file():
        raise FileNotFoundError(f"Video not found: {src_video}")
    if not src_tl.is_file():
        raise FileNotFoundError(f"Timeline not found: {src_tl}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    timeline = json.loads(src_tl.read_text(encoding="utf-8"))

    shot_titles: dict[str, str] | None = None
    if chapter_titles_json:
        raw_map = json.loads(Path(chapter_titles_json).expanduser().resolve().read_text(encoding="utf-8"))
        shot_titles = {str(k): str(v) for k, v in raw_map.items()}

    # 1. Copy final video non-destructively and verify byte count
    dst_video = dst_dir / src_video.name
    shutil.copy2(src_video, dst_video)
    if dst_video.stat().st_size != src_video.stat().st_size:
        raise RuntimeError(f"Byte-count mismatch after copying video to {dst_video}")

    # 2. Export spoken script & Bilibili chapter text
    script_path = export_spoken_script(timeline, dst_dir / "口播定稿全稿.txt")
    chapters = build_bilibili_chapters(
        timeline,
        shot_titles=shot_titles,
        max_chars=max_chapter_chars,
        min_gap_s=min_chapter_gap_s,
    )
    chapters_path = dst_dir / "bilibili_chapters.txt"
    chapters_path.write_text(chapters["editor_text"] + "\n", encoding="utf-8")

    # 3. Copy optional publish doc & cover assets
    copied_covers: list[str] = []
    if covers_dir:
        cdir = Path(covers_dir).expanduser().resolve()
        if not cdir.is_dir():
            raise FileNotFoundError(f"Covers directory not found: {cdir}")
        for item in sorted(cdir.iterdir()):
            if item.is_file() and item.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                shutil.copy2(item, dst_dir / item.name)
                copied_covers.append(item.name)

    copied_publish: str | None = None
    if publish_md:
        pmd = Path(publish_md).expanduser().resolve()
        if not pmd.is_file():
            raise FileNotFoundError(f"Publish doc not found: {pmd}")
        shutil.copy2(pmd, dst_dir / pmd.name)
        copied_publish = pmd.name

    # 4. Optional CC-BY / attribution credits export
    attributions: list[dict[str, str]] = []
    attributions_file: str | None = None
    if asset_manifest:
        attributions = collect_asset_attributions(asset_manifest, used_asset_ids=used_asset_ids)
        if attributions:
            attr_path = dst_dir / "attributions.txt"
            attr_lines = ["# Asset Attributions (Required by License)", ""]
            attr_lines.extend(f"- {c['credit']}" for c in attributions)
            attr_path.write_text("\n".join(attr_lines) + "\n", encoding="utf-8")
            attributions_file = attr_path.name

    manifest: dict[str, Any] = {
        "schema_version": "release_pack_v2",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "out_dir": str(dst_dir),
        "video": {
            "source": str(src_video),
            "filename": dst_video.name,
            "bytes": dst_video.stat().st_size,
        },
        "spoken_script": script_path.name,
        "bilibili_chapters_file": chapters_path.name,
        "chapters": chapters,
        "publish_md": copied_publish,
        "covers": copied_covers,
        "attributions_file": attributions_file,
        "attributions": attributions,
    }
    (dst_dir / "release_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
