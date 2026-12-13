"""Clean CJK-safe Pillow storyboard contact sheets and audio waveform/rhythm charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def load_font(font_path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load TrueType CJK font cleanly with fallback to PIL default."""
    if font_path is not None and font_path.is_file():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _truncate_text(text: str, max_chars: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(1, max_chars - 1)] + "…"


def compute_sample_triplets_sec(start_s: float, end_s: float) -> list[float]:
    """Return steady interior sampling timestamps at 20%, 50%, and 80% of shot duration."""
    s0 = max(0.0, float(start_s))
    s1 = max(s0, float(end_s))
    dur = s1 - s0
    return [
        round(s0 + dur * 0.20, 3),
        round(s0 + dur * 0.50, 3),
        round(s0 + dur * 0.80, 3),
    ]


def select_shot_thumbnail(shot: dict[str, Any], rea_dir: Path | None = None) -> str | None:
    """Pick a steady interior shot thumbnail (`steady_frame` / `mid_frame`), falling back to `first_frame` / `strip`.

    Avoids dissolve-in misclassification where `first_frame` still carries pixels from the preceding shot.
    """
    assets = shot.get("assets") or shot.get("media_refs") or {}
    if not isinstance(assets, dict):
        return None
    candidates: list[str] = []
    for key in ("steady_frame", "mid_frame", "first_frame", "strip"):
        val = assets.get(key)
        if val:
            s_val = str(val).strip()
            if s_val and s_val not in candidates:
                candidates.append(s_val)
    if not candidates:
        return None
    if rea_dir is not None:
        for rel in candidates:
            if (rea_dir / rel).is_file():
                return rel
    return candidates[0]


def render_clean_storyboard(
    asset_pack: dict[str, Any],
    rea_dir: Path,
    out_path: Path,
    *,
    font_path: Path | None = None,
    cols: int = 4,
) -> Path:
    """Render a crisp zero-tofu CJK shot contact sheet linking frame, route, timing, and spoken line."""
    shots = list(asset_pack.get("shots") or [])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not shots:
        img = Image.new("RGB", (960, 240), "#111827")
        draw = ImageDraw.Draw(img)
        draw.text((32, 96), "No shots detected.", fill="#f8fafc", font=load_font(font_path, 22))
        img.save(out_path, quality=92)
        return out_path

    # Compute uniform card size preserving source aspect ratio.
    ingest = asset_pack.get("ingest") or {}
    src_w = max(1, int(ingest.get("work_width") or 1280))
    src_h = max(1, int(ingest.get("work_height") or 720))
    thumb_w = 340
    thumb_h = max(140, min(320, round(thumb_w * (src_h / src_w))))

    header_h = 88
    meta_h = 84
    card_w = thumb_w + 16
    card_h = thumb_h + meta_h
    pad = 16
    rows = (len(shots) + cols - 1) // cols

    canvas_w = pad + cols * (card_w + pad)
    canvas_h = header_h + pad + rows * (card_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#0f172a")
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(font_path, 22)
    font_sub = load_font(font_path, 14)
    font_card = load_font(font_path, 14)
    font_small = load_font(font_path, 12)

    pacing = asset_pack.get("pacing_profile") or {}
    audio = asset_pack.get("audio_profile") or {}
    bpm_txt = f"{audio['tempo_bpm']:.1f} BPM" if audio.get("tempo_bpm") else "无节拍"
    speech_txt = (
        f"口播 {asset_pack.get('copywriting_pack', {}).get('chars_per_minute', 0):.0f} 字/分"
        if audio.get("voice_present")
        else "纯配乐/无口播"
    )
    draw.text(
        (pad, 18),
        f"Video-REA-Studio 分镜总览 ({len(shots)} 镜 / {pacing.get('total_duration', 0):.1f}s)",
        fill="#f8fafc",
        font=font_title,
    )
    draw.text(
        (pad, 50),
        f"节拍: {bpm_txt} | {speech_txt} | 剪辑密度: {pacing.get('cuts_per_minute', 0)} 刀/分 | 平均镜长: {pacing.get('avg_shot_s', 0)}s",
        fill="#94a3b8",
        font=font_sub,
    )

    for idx, shot in enumerate(shots):
        r, c = divmod(idx, cols)
        x0 = pad + c * (card_w + pad)
        y0 = header_h + pad + r * (card_h + pad)

        # Card background & subtle highlight for first 3 seconds (Hook zone).
        is_hook = float(shot.get("start") or 0.0) < 3.0
        border = "#f59e0b" if is_hook else "#334155"
        draw.rectangle([x0, y0, x0 + card_w, y0 + card_h], fill="#1e293b", outline=border, width=2 if is_hook else 1)

        # Paste keyframe thumbnail (steady_frame / mid_frame preferred over dissolve-prone first_frame).
        rel_thumb = select_shot_thumbnail(shot, rea_dir)
        thumb_path = (rea_dir / str(rel_thumb)) if rel_thumb else None
        if thumb_path and thumb_path.is_file():
            with Image.open(thumb_path) as im:
                rgb = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                canvas.paste(rgb, (x0 + 8, y0 + 8))
        else:
            draw.rectangle([x0 + 8, y0 + 8, x0 + 8 + thumb_w, y0 + 8 + thumb_h], fill="#0b1120")

        # Top-left pill on thumbnail: shot index + timing.
        badge = f"#{shot['index']} {shot['start']:.2f}-{shot['end']:.2f}s ({shot['transition_in']})"
        if is_hook:
            badge = "HOOK " + badge
        bbox = draw.textbbox((x0 + 18, y0 + 14), badge, font=font_small)
        pill_r = min(x0 + thumb_w, bbox[2] + 8)
        draw.rectangle([x0 + 12, y0 + 12, pill_r, y0 + 34], fill="#0f172acc" if not is_hook else "#b45309")
        draw.text((x0 + 18, y0 + 14), badge, fill="#f8fafc", font=font_small)

        # Metadata text below thumbnail (explicitly separates tool signal vs Agent review).
        ty = y0 + thumb_h + 14
        src_mark = "[复核]" if shot.get("production_source") == "review" else "[信号]"
        route_line = f"{src_mark}{shot['production_label_zh']} ({shot['production_confidence']:.2f})"
        if shot.get("shot_size"):
            route_line += f" | {shot['shot_size']}"
        draw.text((x0 + 10, ty), _truncate_text(route_line, 28), fill="#38bdf8", font=font_card)

        spoken = str(shot.get("spoken_text") or "").strip()
        on_screen = " / ".join(shot.get("on_screen_texts") or [])
        second_line = f"台词: {spoken}" if spoken else (f"画面字: {on_screen}" if on_screen else "（无语音 / 画面推进）")
        draw.text((x0 + 10, ty + 24), _truncate_text(second_line, 26), fill="#e2e8f0", font=font_small)

        sfx_note = f"SFX: {len(shot.get('sfx_hits') or [])}处" if shot.get("sfx_hits") else ""
        nar_note = str(shot.get("narrative_function_tag") or shot.get("narrative_point") or "")
        third_line = " | ".join(p for p in (nar_note, sfx_note) if p)
        if third_line:
            draw.text((x0 + 10, ty + 45), _truncate_text(third_line, 28), fill="#fbbf24", font=font_small)

    canvas.save(out_path, quality=92)
    return out_path


def compute_energy_scale(values: list[float]) -> tuple[float, float]:
    """Compute non-clipping (lo_db, hi_db) bounds for spectral/RMS energy curves."""
    if not values:
        return -40.0, 20.0
    all_vals = sorted(values)
    active = [v for v in all_vals if v > -80.0]
    hi_db = all_vals[-1] + 2.0
    if active:
        p5_idx = max(0, int(len(active) * 0.05))
        lo_db = min(active[p5_idx] - 6.0, hi_db - 12.0)
    else:
        lo_db = min(all_vals[0], hi_db - 12.0)
    if hi_db - lo_db < 6.0:
        lo_db = hi_db - 6.0
    return round(lo_db, 2), round(hi_db, 2)


def render_clean_audio_chart(
    asset_pack: dict[str, Any],
    out_path: Path,
    *,
    font_path: Path | None = None,
) -> Path:
    """Render an unambiguous CJK-labeled timeline combining energy curve, speech, BGM, beats, and SFX."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio = asset_pack.get("audio_profile") or {}
    asr_lines = (asset_pack.get("copywriting_pack") or {}).get("timestamped_lines") or []
    shots = asset_pack.get("shots") or []
    duration = max(1.0, float(audio.get("duration") or (asset_pack.get("pacing_profile") or {}).get("total_duration") or 1.0))

    w, h = 1280, 460
    pad_l, pad_r = 76, 36
    plot_w = w - pad_l - pad_r
    img = Image.new("RGB", (w, h), "#0f172a")
    draw = ImageDraw.Draw(img)

    font_title = load_font(font_path, 20)
    font_sub = load_font(font_path, 13)
    font_tiny = load_font(font_path, 11)

    def x_at(t: float) -> int:
        return round(pad_l + (max(0.0, min(duration, t)) / duration) * plot_w)

    bpm_str = f"{audio['tempo_bpm']:.1f} BPM ({audio.get('musical_key') or '未知调性'})" if audio.get("tempo_bpm") else "无稳定 BPM"
    speech_str = f"已校验口播 {len(asr_lines)} 段" if audio.get("voice_present") else "纯配乐/无口播"
    draw.text((pad_l, 16), f"音画时间轴与能量分布 — {bpm_str} | {speech_str} | 音效 {audio.get('sfx_count', 0)} 处", fill="#f8fafc", font=font_title)

    # Energy plot box
    ey0, ey1 = 68, 226
    draw.rectangle([pad_l, ey0, pad_l + plot_w, ey1], fill="#1e293b", outline="#334155")
    draw.text((14, ey0 + 4), "能量曲线\n(相对dB)", fill="#94a3b8", font=font_tiny)

    # Highlight first 3s hook zone
    hx1 = x_at(min(3.0, duration))
    draw.rectangle([pad_l, ey0 + 1, hx1, ey1 - 1], fill="#451a03")
    draw.text((pad_l + 6, ey0 + 6), "Hook 0-3s", fill="#fbbf24", font=font_tiny)

    # Draw beat ticks faintly inside plot
    for bt in audio.get("beats") or []:
        bx = x_at(float(bt))
        draw.line([(bx, ey0 + 2), (bx, ey1 - 2)], fill="#334155", width=1)

    # Draw shot boundaries
    for s in shots:
        sx = x_at(float(s["start"]))
        draw.line([(sx, ey0), (sx, ey1)], fill="#475569", width=1)

    # Draw RMS/spectral energy polyline with dynamic non-clipping vertical scaling
    curve = audio.get("energy_curve") or []
    raw_pairs: list[tuple[float, float]] = []
    n_pts = len(curve)
    for idx_pt, item in enumerate(curve):
        if isinstance(item, (int, float)):
            t_val = (idx_pt / max(1, n_pts - 1)) * duration
            db_val = float(item)
        elif isinstance(item, dict):
            t_val = float(item.get("t") or 0.0)
            db_val = float(item.get("db") or -60.0)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            t_val = float(item[0])
            db_val = float(item[1])
        else:
            continue
        raw_pairs.append((t_val, db_val))

    lo_db, hi_db = compute_energy_scale([v for _, v in raw_pairs])

    span_db = max(1e-6, hi_db - lo_db)
    pts: list[tuple[int, int]] = []
    for t_val, db_val in raw_pairs:
        norm = max(0.0, min(1.0, (db_val - lo_db) / span_db))
        py = round(ey1 - 8 - norm * (ey1 - ey0 - 16))
        pts.append((x_at(t_val), py))
    if len(pts) >= 2:
        poly_pts = [(pts[0][0], ey1 - 2), *pts, (pts[-1][0], ey1 - 2)]
        draw.polygon(poly_pts, fill="#0c4a6e")
        draw.line(pts, fill="#38bdf8", width=2)

    # Draw dynamic dB guide lines and labels after fill so text stays clearly readable
    mid_db = round(lo_db + span_db * 0.5, 0)
    upper_db = round(lo_db + span_db * 0.85, 0)
    lower_db = round(lo_db + span_db * 0.15, 0)
    for ref_db in (upper_db, mid_db, lower_db):
        norm_ref = max(0.0, min(1.0, (ref_db - lo_db) / span_db))
        ry = round(ey1 - 8 - norm_ref * (ey1 - ey0 - 16))
        draw.line([(pad_l, ry), (pad_l + plot_w, ry)], fill="#293548", width=1)
        sign = "+" if ref_db > 0 else ""
        draw.text((pad_l + plot_w - 50, ry - 12), f"{sign}{int(ref_db)}dB", fill="#94a3b8", font=font_tiny)

    # Lane 1: Verified Speech ASR segments
    sy0, sy1 = 248, 286
    draw.rectangle([pad_l, sy0, pad_l + plot_w, sy1], fill="#1e293b", outline="#334155")
    draw.text((14, sy0 + 10), "口播ASR", fill="#94a3b8", font=font_sub)
    for seg in asr_lines:
        x0, x1 = x_at(float(seg["start"])), max(x_at(float(seg["start"])) + 3, x_at(float(seg["end"])))
        draw.rectangle([x0, sy0 + 5, x1, sy1 - 5], fill="#10b981")

    # Lane 2: BGM segments
    my0, my1 = 300, 338
    draw.rectangle([pad_l, my0, pad_l + plot_w, my1], fill="#1e293b", outline="#334155")
    draw.text((14, my0 + 10), "BGM轨", fill="#94a3b8", font=font_sub)
    for seg in audio.get("music_segments") or []:
        if isinstance(seg, (list, tuple)) and len(seg) >= 2:
            x0, x1 = x_at(float(seg[0])), max(x_at(float(seg[0])) + 3, x_at(float(seg[1])))
            draw.rectangle([x0, my0 + 6, x1, my1 - 6], fill="#6366f1")

    # Lane 3: SFX markers
    fy0, fy1 = 352, 390
    draw.rectangle([pad_l, fy0, pad_l + plot_w, fy1], fill="#1e293b", outline="#334155")
    draw.text((14, fy0 + 10), "音效点", fill="#94a3b8", font=font_sub)
    for ev in audio.get("sfx_events") or []:
        ex = x_at(float(ev.get("t") or 0.0))
        color = "#f59e0b" if ev.get("sync_with_visual") else "#94a3b8"
        draw.line([(ex, fy0 + 4), (ex, fy1 - 4)], fill=color, width=2)

    # Time axis ticks
    tick_step = 5.0 if duration <= 45 else (10.0 if duration <= 120 else 20.0)
    t_tick = 0.0
    while t_tick <= duration + 0.01:
        tx = x_at(t_tick)
        draw.line([(tx, fy1), (tx, fy1 + 6)], fill="#64748b", width=1)
        draw.text((max(pad_l - 8, tx - 10), fy1 + 10), f"{t_tick:.0f}s", fill="#94a3b8", font=font_sub)
        t_tick += tick_step

    img.save(out_path, quality=92)
    return out_path
