"""Multi-track synchronized rhythm spectrum chart (`节奏谱.png`) rendered cleanly with CJK fonts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from video_rea_studio.rhythm_engine import format_mmss
from video_rea_studio.visuals import load_font

_SEG_PALETTE: tuple[str, ...] = (
    "#1e3a5f",
    "#1f4d4f",
    "#3b3161",
    "#4a3824",
    "#1e463a",
    "#472b47",
)

_REHOOK_COLORS: dict[str, str] = {
    "新问题": "#f43f5e",
    "提问": "#f43f5e",
    "比喻": "#f59e0b",
    "亮数字": "#ec4899",
    "讲故事": "#a855f7",
    "画面大变化": "#eab308",
}


def render_rhythm_chart(
    rhythm_tracks: dict[str, Any],
    segments_measured: list[dict[str, Any]],
    rehooks: list[dict[str, Any]],
    out_path: Path,
    *,
    title: str = "视频节奏谱",
    font_path: Path | None = None,
) -> Path:
    """Render an 8-track shared-time-axis PNG clearly distinguishing Tool Measured vs Agent Judgment."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, float(rhythm_tracks.get("duration") or 1.0))

    w, h = 1660, 990
    pad_l, pad_r = 168, 44
    plot_w = w - pad_l - pad_r

    img = Image.new("RGB", (w, h), "#0b1120")
    draw = ImageDraw.Draw(img)

    font_title = load_font(font_path, 24)
    font_sub = load_font(font_path, 14)
    font_lbl = load_font(font_path, 14)
    font_small = load_font(font_path, 12)
    font_tiny = load_font(font_path, 11)

    def x_at(t: float) -> int:
        return round(pad_l + (max(0.0, min(duration, t)) / duration) * plot_w)

    # Header
    draw.text((24, 16), f"节奏谱｜{title}（全长 {format_mmss(duration)}）", fill="#f8fafc", font=font_title)
    draw.text(
        (24, 50),
        "全轨共用同一横轴时间线  |  青/绿/蓝/紫轨 = 〔工具测量〕客观信号  |  顶部段落块 & 底部 ◆ = 〔Agent 判断〕结构与再钩点",
        fill="#94a3b8",
        font=font_sub,
    )

    # Track layout definitions: (y0, y1, label, tag, tag_color)
    tracks: list[tuple[int, int, str, str, str]] = [
        (86, 152, "段落结构", "Agent判断", "#f59e0b"),
        (166, 294, "画面变化 / 切镜", "工具测量", "#38bdf8"),
        (308, 430, "口播语速 (字/分)", "工具测量", "#10b981"),
        (444, 514, "停顿 (≥0.4s/≥0.8s)", "工具测量", "#fb923c"),
        (528, 604, "配乐 & 段落变化", "工具测量", "#818cf8"),
        (618, 682, "音效事件", "工具测量", "#facc15"),
        (696, 804, "字幕 / 花字密度", "工具测量", "#2dd4bf"),
        (818, 922, "再钩点 (抓注意力)", "Agent判断", "#f43f5e"),
    ]

    # Shared vertical grid lines across all tracks
    tick_step = 5.0 if duration <= 45.0 else (15.0 if duration <= 150.0 else 30.0)
    top_y, bot_y = tracks[0][0], tracks[-1][1]
    t_tick = 0.0
    tick_positions: list[tuple[float, int]] = []
    while t_tick <= duration + 0.01:
        tx = x_at(t_tick)
        tick_positions.append((t_tick, tx))
        t_tick += tick_step

    # Draw track frames and left labels first
    for y0, y1, lbl, tag, tag_c in tracks:
        bg_fill = "#151d2e" if tag == "Agent判断" else "#111827"
        border_c = "#475569" if tag == "Agent判断" else "#263248"
        draw.rectangle([pad_l, y0, pad_l + plot_w, y1], fill=bg_fill, outline=border_c, width=1)
        ym = (y0 + y1) // 2
        draw.text((18, ym - 16), lbl, fill="#e2e8f0", font=font_lbl)
        draw.text((18, ym + 4), f"[{tag}]", fill=tag_c, font=font_tiny)

    # Vertical grid lines + segment boundary guides spanning all tracks
    for _, tx in tick_positions:
        draw.line([(tx, top_y), (tx, bot_y)], fill="#1e293b", width=1)
    for seg in segments_measured:
        sx = x_at(float(seg["start_s"]))
        if sx > pad_l + 2:
            draw.line([(sx, top_y), (sx, bot_y)], fill="#334155", width=1)

    def _fit_text(txt: str, font_obj: Any, max_px: int) -> str:
        if max_px <= 10:
            return ""
        if draw.textlength(txt, font=font_obj) <= max_px:
            return txt
        cur = txt
        while len(cur) > 1 and draw.textlength(cur + "…", font=font_obj) > max_px:
            cur = cur[:-1]
        return cur + "…" if draw.textlength(cur + "…", font=font_obj) <= max_px else cur

    # Track 1: Segments (Agent Judgment)
    y0, y1 = tracks[0][0], tracks[0][1]
    if segments_measured:
        for idx, seg in enumerate(segments_measured):
            x0 = x_at(float(seg["start_s"]))
            x1 = max(x0 + 2, x_at(float(seg["end_s"])))
            color = _SEG_PALETTE[idx % len(_SEG_PALETTE)]
            draw.rectangle([x0 + 1, y0 + 2, x1 - 1, y1 - 2], fill=color, outline="#64748b", width=1)
            seg_w = x1 - x0
            short_title = str(seg["title"])
            share_lbl = str(seg["share_label"])
            if seg_w >= 86:
                draw.text((x0 + 6, y0 + 10), _fit_text(short_title, font_small, seg_w - 10), fill="#f8fafc", font=font_small)
                sub_line = _fit_text(f"{seg['time_range']} ({share_lbl})", font_tiny, seg_w - 10)
                draw.text((x0 + 6, y0 + 34), sub_line, fill="#cbd5e1", font=font_tiny)
            elif seg_w >= 38:
                draw.text((x0 + 4, y0 + 12), _fit_text(short_title, font_tiny, seg_w - 6), fill="#f8fafc", font=font_tiny)
                draw.text((x0 + 4, y0 + 34), share_lbl, fill="#cbd5e1", font=font_tiny)
            elif seg_w >= 18:
                draw.text((x0 + 3, y0 + 14), f"#{idx + 1}", fill="#f8fafc", font=font_tiny)
                draw.text((x0 + 3, y0 + 34), share_lbl, fill="#cbd5e1", font=font_tiny)
    else:
        draw.text((pad_l + 16, y0 + 22), "（待 Agent 填写 breakdown_tasks.json 分段后显示段落色块）", fill="#94a3b8", font=font_small)

    # Track 2: Visual change density (10s window, 次/分) + cut ticks
    y0, y1 = tracks[1][0], tracks[1][1]
    vis_curve = list(rhythm_tracks.get("visual_change_curve") or [])
    vis_max = max([float(v) for _, v in vis_curve] + [30.0]) * 1.12
    for ct in rhythm_tracks.get("cuts") or []:
        cx = x_at(float(ct))
        draw.line([(cx, y0 + 2), (cx, y0 + 16)], fill="#64748b", width=1)
    if len(vis_curve) >= 2:
        pts = [(x_at(float(t)), round(y1 - 8 - (float(v) / vis_max) * (y1 - y0 - 24))) for t, v in vis_curve]
        draw.polygon([(pts[0][0], y1 - 2), *pts, (pts[-1][0], y1 - 2)], fill="#0c4a6e")
        draw.line(pts, fill="#38bdf8", width=2)
    for frac in (0.5, 0.9):
        ref_v = round(vis_max * frac)
        ry = round(y1 - 8 - frac * (y1 - y0 - 24))
        draw.line([(pad_l, ry), (pad_l + plot_w, ry)], fill="#1e293b", width=1)
        draw.text((pad_l + plot_w - 64, ry - 12), f"{ref_v}次/分", fill="#7dd3fc", font=font_tiny)
    draw.text((pad_l + 8, y0 + 4), "顶部短竖线=切镜点 | 曲线=10秒窗口画面变化密度", fill="#94a3b8", font=font_tiny)

    # Track 3: Speech rate (10s window, 字/分)
    y0, y1 = tracks[2][0], tracks[2][1]
    sp_curve = list(rhythm_tracks.get("speech_rate_curve") or [])
    sp_vals = [float(v) for _, v in sp_curve]
    sp_max = max(sp_vals + [200.0]) * 1.12
    if len(sp_curve) >= 2:
        pts = [(x_at(float(t)), round(y1 - 8 - (float(v) / sp_max) * (y1 - y0 - 22))) for t, v in sp_curve]
        draw.polygon([(pts[0][0], y1 - 2), *pts, (pts[-1][0], y1 - 2)], fill="#064e3b")
        draw.line(pts, fill="#10b981", width=2)
        non_zero = [v for v in sp_vals if v > 20.0]
        if non_zero:
            mean_sp = round(sum(non_zero) / len(non_zero))
            my = round(y1 - 8 - (mean_sp / sp_max) * (y1 - y0 - 22))
            draw.line([(pad_l, my), (pad_l + plot_w, my)], fill="#059669", width=1)
            draw.text((pad_l + plot_w - 94, my - 13), f"均值 {mean_sp}字/分", fill="#6ee7b7", font=font_tiny)
    draw.text((pad_l + 8, y0 + 4), f"峰值 {round(max(sp_vals, default=0.0))} 字/分（10秒滑动窗口）", fill="#94a3b8", font=font_tiny)

    # Track 4: Pauses (>=0.4s normal, >=0.8s bold)
    y0, y1 = tracks[3][0], tracks[3][1]
    pauses = list(rhythm_tracks.get("pauses") or [])
    strong_cnt = 0
    for p in pauses:
        px = x_at(float(p.get("end") or p.get("t") or 0.0))
        dur_p = float(p.get("dur") or 0.0)
        if dur_p >= 0.8:
            strong_cnt += 1
            draw.line([(px, y0 + 8), (px, y1 - 8)], fill="#f97316", width=4)
            draw.ellipse([px - 4, y0 + 6, px + 4, y0 + 14], fill="#ef4444")
        else:
            draw.line([(px, y0 + 22), (px, y1 - 10)], fill="#fbbf24", width=2)
    draw.text((pad_l + 8, y0 + 4), f"细黄线 ≥0.4s ({len(pauses)}处) | 粗橙红点 ≥0.8s ({strong_cnt}处)", fill="#94a3b8", font=font_tiny)

    # Track 5: Music ribbons + section changes
    y0, y1 = tracks[4][0], tracks[4][1]
    for seg in rhythm_tracks.get("music_segments") or []:
        if isinstance(seg, (list, tuple)) and len(seg) >= 2:
            x0, x1 = x_at(float(seg[0])), max(x_at(float(seg[0])) + 2, x_at(float(seg[1])))
            draw.rectangle([x0, y0 + 22, x1, y1 - 12], fill="#4f46e5")
    for sc in rhythm_tracks.get("music_section_changes") or []:
        sx = x_at(float(sc))
        draw.line([(sx, y0 + 6), (sx, y1 - 4)], fill="#c084fc", width=2)
    draw.text(
        (pad_l + 8, y0 + 4),
        f"靛蓝带=配乐响起 ({len(rhythm_tracks.get('music_segments') or [])}段) | 亮紫竖线=配乐段落变化 ({len(rhythm_tracks.get('music_section_changes') or [])}处)",
        fill="#94a3b8",
        font=font_tiny,
    )

    # Track 6: SFX events
    y0, y1 = tracks[5][0], tracks[5][1]
    sfx_ts = list(rhythm_tracks.get("sfx_events") or [])
    for st in sfx_ts:
        sx = x_at(float(st))
        draw.line([(sx, y0 + 16), (sx, y1 - 8)], fill="#facc15", width=2)
    draw.text((pad_l + 8, y0 + 4), f"检出音效点共 {len(sfx_ts)} 处", fill="#94a3b8", font=font_tiny)

    # Track 7: Text / subtitle / huazi density (10s window)
    y0, y1 = tracks[6][0], tracks[6][1]
    tx_curve = list(rhythm_tracks.get("text_density_curve") or [])
    tx_vals = [float(v) for _, v in tx_curve]
    tx_max = max(tx_vals + [10.0]) * 1.15
    if len(tx_curve) >= 2:
        pts = [(x_at(float(t)), round(y1 - 8 - (float(v) / tx_max) * (y1 - y0 - 22))) for t, v in tx_curve]
        draw.polygon([(pts[0][0], y1 - 2), *pts, (pts[-1][0], y1 - 2)], fill="#115e59")
        draw.line(pts, fill="#2dd4bf", width=2)
    draw.text((pad_l + 8, y0 + 4), f"新屏幕文字出现密度（峰值 {round(max(tx_vals, default=0.0))} 条/分）", fill="#94a3b8", font=font_tiny)

    # Track 8: Re-hooks (Agent Judgment — visually distinct diamonds + labels)
    y0, y1 = tracks[7][0], tracks[7][1]
    draw.text((pad_l + 8, y0 + 4), "◆ = 〔Agent 判断〕重新抓注意力的再钩点（与上方工具测量轨独立标注）", fill="#fda4af", font=font_tiny)
    if rehooks:
        sorted_rh = sorted(rehooks, key=lambda r: float(r.get("t") or 0.0))
        last_lbl_right = [-999, -999]
        for idx_r, rh in enumerate(sorted_rh):
            rt = float(rh.get("t") or 0.0)
            rx = x_at(rt)
            rtype = str(rh.get("type") or "再钩").strip()
            rc = _REHOOK_COLORS.get(rtype, "#f43f5e")
            row_i = idx_r % 2
            cy = y0 + 36 if row_i == 0 else y0 + 68
            # Draw diamond marker
            r_sz = 6
            draw.polygon([(rx, cy - r_sz), (rx + r_sz, cy), (rx, cy + r_sz), (rx - r_sz, cy)], fill=rc, outline="#fff1f2")
            draw.line([(rx, y0 + 18), (rx, cy - r_sz)], fill="#475569", width=1)
            lbl_txt = f"{format_mmss(rt)} {rtype}"
            lbl_w = int(draw.textlength(lbl_txt, font=font_tiny))
            if rx + 8 + lbl_w <= pad_l + plot_w - 4:
                tx_pos = rx + 9
            else:
                tx_pos = max(pad_l + 4, rx - lbl_w - 9)
            if tx_pos >= last_lbl_right[row_i] + 4:
                draw.text((tx_pos, cy - 7), lbl_txt, fill="#fecdd3", font=font_tiny)
                last_lbl_right[row_i] = tx_pos + lbl_w
    else:
        draw.text((pad_l + 16, y0 + 44), "（待 Agent 在 breakdown_tasks.json 中标注 rehooks 后显示）", fill="#94a3b8", font=font_small)

    # Bottom shared time axis
    axis_y = tracks[-1][1] + 6
    draw.line([(pad_l, axis_y), (pad_l + plot_w, axis_y)], fill="#64748b", width=1)
    for t_val, tx in tick_positions:
        draw.line([(tx, axis_y), (tx, axis_y + 6)], fill="#94a3b8", width=1)
        draw.text((max(pad_l - 12, tx - 14), axis_y + 10), format_mmss(t_val), fill="#cbd5e1", font=font_small)
    end_x = x_at(duration)
    draw.text((max(pad_l, end_x - 24), axis_y + 28), f"结束 {format_mmss(duration)}", fill="#64748b", font=font_tiny)

    img.save(out_path)
    return out_path
