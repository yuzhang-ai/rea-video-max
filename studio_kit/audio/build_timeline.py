"""Generic breathing-pace timeline & <=16-char zero-broken-word subtitle builder.

Extracted and parameterized for Video-REA-Studio production pipelines (30 fps default)
with optional word-level timestamp alignment (`--word-align none|json:<path>|faster-whisper`).

Usage:
  Provisional (duration estimated from text):
    python studio_kit/audio/build_timeline.py --meta script_meta.json --out-json timeline.json --provisional

  Final (measured from cloned/recorded WAV files 001.wav..NNN.wav):
    python studio_kit/audio/build_timeline.py --meta script_meta.json --wav-dir wavs/ --out-json timeline.json --out-wav voice.wav

  With word-level alignment (JSON or faster-whisper):
    python studio_kit/audio/build_timeline.py --meta script_meta.json --out-json timeline.json --provisional --word-align json:words.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def probe_duration(wav_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(wav_path),
        ]
    )
    return float(out.decode().strip())


def estimate_duration(tts_text: str) -> float:
    cn_chars = len(re.findall(r"[\u4e00-\u9fff]", tts_text))
    en_words = len(re.findall(r"[A-Za-z0-9]+", tts_text))
    puncts = len(re.findall(r"[，。；：？！、]", tts_text))
    est = (cn_chars + en_words * 1.6) / 4.55 + puncts * 0.10 + 0.14
    return round(max(1.25, est), 3)


def visual_len(text: str) -> int:
    """Count visual width units (CJK=1, ASCII word/digits ~0.55 per char)."""
    clean = re.sub(r"[，。；：？！、——\s「」『』]", "", text)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", clean))
    ascii_chars = len(re.findall(r"[A-Za-z0-9./_-]", clean))
    return cjk + round(ascii_chars * 0.55)


def split_clause_to_short(text: str, max_len: int = 16) -> list[str]:
    """Split spoken Chinese text into <=max_len visual-unit screen captions without breaking English words."""
    raw_parts = [p.strip() for p in re.split(r"[，。；：？！、—]+", text) if p.strip()]
    merged: list[str] = []
    for p in raw_parts:
        if merged and (
            visual_len(merged[-1]) + visual_len(p) + 1 <= max_len - 1
            or (visual_len(merged[-1]) <= 4 and visual_len(merged[-1]) + visual_len(p) + 1 <= max_len + 2)
        ):
            merged[-1] = f"{merged[-1]}，{p}"
        else:
            merged.append(p)

    out: list[str] = []
    token_re = re.compile(r"[A-Za-z0-9./_+-]+(?:\s+[A-Za-z0-9./_+-]+)*|[\u4e00-\u9fff]|[^\s]")
    break_before = {
        "但", "却", "把", "让", "而", "或", "并", "就", "才", "也", "都", "越", "再",
        "刚", "能", "给", "和", "跟", "对", "在", "从", "到", "靠", "用", "挑", "看", "写",
    }
    break_after = {"的", "了", "着", "后", "里", "时", "上", "中", "下", "」", "）"}

    for seg in merged:
        if visual_len(seg) <= max_len:
            out.append(seg)
            continue
        toks = token_re.findall(seg)
        total_v = visual_len(seg)
        n_chunks = 2 if total_v <= max_len * 2 else 3
        if n_chunks == 2:
            best_idx = -1
            best_score = 999.0
            for ti in range(1, len(toks) - 1):
                left_s = "".join(toks[:ti]).strip()
                right_s = "".join(toks[ti:]).strip()
                lv, rv = visual_len(left_s), visual_len(right_s)
                if lv <= max_len and rv <= max_len and lv >= 5 and rv >= 5:
                    good = (toks[ti - 1] in break_after) or (toks[ti] in break_before)
                    score = abs(lv - rv) - (4.5 if good else 0.0)
                    if score < best_score:
                        best_score = score
                        best_idx = ti
            if best_idx != -1:
                out.append("".join(toks[:best_idx]).strip())
                out.append("".join(toks[best_idx:]).strip())
                continue
        cur: list[str] = []
        target = max(8.0, total_v / n_chunks)
        for ti, tk in enumerate(toks):
            cur.append(tk)
            joined = "".join(cur)
            rem = "".join(toks[ti + 1 :])
            if not rem:
                continue
            cur_len = visual_len(joined)
            rem_len = visual_len(rem)
            next_tk = toks[ti + 1]
            good_boundary = (tk in break_after) or (next_tk in break_before)
            if (cur_len >= target - 1 and rem_len >= 5 and good_boundary) or cur_len >= max_len:
                out.append(joined.strip())
                cur = []
        if cur:
            last_str = "".join(cur).strip()
            if out and visual_len(last_str) <= 3 and visual_len(out[-1]) + visual_len(last_str) <= max_len + 2:
                out[-1] = out[-1] + last_str
            else:
                out.append(last_str)

    return [c.strip(" ，、；：") for c in out if c.strip(" ，、；：")]


def build_subtitle_cues(
    lines_out: list[dict[str, Any]],
    *,
    manual_splits: dict[int, list[str]] | None = None,
    max_len: int = 16,
) -> list[dict[str, Any]]:
    splits = manual_splits or {}
    cues: list[dict[str, Any]] = []
    cid = 1
    for ln in lines_out:
        chunks = splits.get(int(ln["i"])) or split_clause_to_short(str(ln["sub"]), max_len=max_len)
        if not chunks:
            continue
        weights = [max(2, visual_len(c)) for c in chunks]
        total_w = sum(weights)
        s_f = int(ln["startFrame"])
        e_f = int(ln["endFrame"])
        span = max(len(chunks), e_f - s_f)
        min_dur = min(12, max(1, span // max(1, len(chunks))))
        min_rem = min(10, max(1, span // max(1, len(chunks) * 2)))
        cur_f = s_f
        for idx, (chunk, w) in enumerate(zip(chunks, weights)):
            if idx == len(chunks) - 1:
                next_f = e_f
            else:
                rem_chunks = len(chunks) - 1 - idx
                dur_f = max(min_dur, round(span * (w / total_w)))
                next_f = max(cur_f + 1, min(e_f - min_rem * rem_chunks, cur_f + dur_f))
            cues.append(
                {
                    "id": cid,
                    "line": ln["i"],
                    "shot": ln["shot"],
                    "text": chunk,
                    "visualLen": visual_len(chunk),
                    "startFrame": cur_f,
                    "endFrame": max(cur_f + 1, next_f),
                }
            )
            cid += 1
            cur_f = next_f
    return cues


def _normalize_word_entry(
    raw: dict[str, Any],
    *,
    offset_sec: float,
    fps: int,
    clamp_bounds: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    word_text = str(raw.get("word") if raw.get("word") is not None else raw.get("text", "")).strip()
    if not word_text:
        return None
    raw_start = raw.get("startSec") if raw.get("startSec") is not None else raw.get("start")
    raw_end = raw.get("endSec") if raw.get("endSec") is not None else raw.get("end")
    if raw_start is None or raw_end is None:
        return None
    s_sec = float(raw_start) + offset_sec
    e_sec = float(raw_end) + offset_sec
    if clamp_bounds is not None:
        lo, hi = clamp_bounds
        s_sec = max(lo, min(hi, s_sec))
        e_sec = max(s_sec, min(hi, e_sec))
    else:
        s_sec = max(0.0, s_sec)
        e_sec = max(s_sec, e_sec)
    s_frame = round(s_sec * fps)
    e_frame = max(s_frame + 1, round(e_sec * fps))
    return {
        "word": word_text,
        "startSec": round(s_sec, 3),
        "endSec": round(e_sec, 3),
        "startFrame": s_frame,
        "endFrame": e_frame,
    }


def _assign_master_words_to_lines(
    raw_words: list[dict[str, Any]],
    lines_out: list[dict[str, Any]],
    fps: int,
    *,
    tolerance_s: float = 0.25,
) -> dict[int, list[dict[str, Any]]]:
    by_line: dict[int, list[dict[str, Any]]] = {int(ln["i"]): [] for ln in lines_out}
    if not lines_out or not raw_words:
        return by_line

    for raw in raw_words:
        norm = _normalize_word_entry(raw, offset_sec=0.0, fps=fps)
        if norm is None:
            continue
        mid = 0.5 * (float(norm["startSec"]) + float(norm["endSec"]))
        best_line: int | None = None
        best_dist = float("inf")
        for ln in lines_out:
            ls = float(ln["start"])
            le = float(ln["end"])
            if ls <= mid <= le:
                best_line = int(ln["i"])
                best_dist = 0.0
                break
            dist = min(abs(mid - ls), abs(mid - le))
            if dist < best_dist:
                best_dist = dist
                best_line = int(ln["i"])
        if best_line is not None and best_dist <= tolerance_s:
            by_line[best_line].append(norm)
    return by_line


def load_word_alignments_json(
    json_path: Path,
    lines_out: list[dict[str, Any]],
    fps: int,
) -> dict[int, list[dict[str, Any]]]:
    """Load word timestamps from JSON and map to master-timeline `lines[].words[]`.

    Supported JSON layouts:
    1. Per-line map: `{"1": [{"word": "...", "start": 0.0, "end": 0.3}], ...}`
       (or wrapped in `{"timebase": "line_relative"|"master", "lines": {"1": [...]}}`).
    2. Per-line list: `{"lines": [{"i": 1, "words": [...]}, ...]}`.
    3. Flat master-timeline word list: `[{"word": "...", "start": 1.2, "end": 1.5}, ...]`
       or `{"words": [...]}` or `{"segments": [{"words": [...]}]}`.
    """
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    by_line: dict[int, list[dict[str, Any]]] = {int(ln["i"]): [] for ln in lines_out}
    line_map = {int(ln["i"]): ln for ln in lines_out}

    if isinstance(payload, list):
        return _assign_master_words_to_lines(payload, lines_out, fps)

    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported word alignment JSON structure in {json_path}")

    explicit_tb = str(payload.get("timebase") or "").strip().lower()

    # Case 3a: {"words": [...]}
    if isinstance(payload.get("words"), list):
        return _assign_master_words_to_lines(payload["words"], lines_out, fps)

    # Case 3b: Whisper-style {"segments": [{"words": [...]}]}
    if isinstance(payload.get("segments"), list):
        flat: list[dict[str, Any]] = []
        for seg in payload["segments"]:
            if isinstance(seg, dict) and isinstance(seg.get("words"), list):
                flat.extend(w for w in seg["words"] if isinstance(w, dict))
        return _assign_master_words_to_lines(flat, lines_out, fps)

    # Case 1/2: Per-line mapping or list
    per_line_raw: dict[int, list[dict[str, Any]]] = {}
    lines_node = payload.get("lines")
    if isinstance(lines_node, list):
        for item in lines_node:
            if isinstance(item, dict) and "i" in item and isinstance(item.get("words"), list):
                per_line_raw[int(item["i"])] = [w for w in item["words"] if isinstance(w, dict)]
    elif isinstance(lines_node, dict):
        for k, v in lines_node.items():
            if str(k).isdigit() and isinstance(v, list):
                per_line_raw[int(k)] = [w for w in v if isinstance(w, dict)]
    else:
        for k, v in payload.items():
            if str(k).isdigit() and isinstance(v, list):
                per_line_raw[int(k)] = [w for w in v if isinstance(w, dict)]

    for line_i, raw_words in per_line_raw.items():
        ln = line_map.get(line_i)
        if ln is None:
            continue
        ln_start = float(ln["start"])
        ln_end = float(ln["end"])
        ln_dur = max(0.01, ln_end - ln_start)

        use_master = explicit_tb == "master"
        if not explicit_tb and raw_words and ln_start > 0.5:
            first_start_raw = raw_words[0].get("startSec")
            if first_start_raw is None:
                first_start_raw = raw_words[0].get("start")
            if first_start_raw is not None:
                fs = float(first_start_raw)
                # Auto-detect master-timeline timestamps when they already fall inside [ln_start, ln_end]
                # and exceed line-relative duration.
                if fs >= ln_start - 0.05 and fs > ln_dur + 0.05:
                    use_master = True

        offset = 0.0 if use_master else ln_start
        norm_list: list[dict[str, Any]] = []
        for raw in raw_words:
            norm = _normalize_word_entry(
                raw,
                offset_sec=offset,
                fps=fps,
                clamp_bounds=(ln_start, ln_end),
            )
            if norm is not None:
                norm_list.append(norm)
        by_line[line_i] = norm_list

    return by_line


def _discover_faster_whisper_python() -> str | None:
    env_py = os.getenv("FW_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    candidates = [
        Path.home() / ".cache" / "video-to-subtitle-summary" / "faster-whisper-venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        ),
        Path(__file__).resolve().parents[2] / ".venv-asr" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        ),
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def align_words_faster_whisper(
    lines_out: list[dict[str, Any]],
    fps: int,
    *,
    wavs: list[Path] | None = None,
    master_wav: Path | None = None,
    model_size: str = "small",
    language: str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Extract word timestamps via `faster-whisper` (in-process or via discovered FW_PYTHON venv)."""
    if not wavs and not (master_wav and master_wav.is_file()):
        raise ValueError(
            "--word-align faster-whisper requires --wav-dir (per-line WAVs) or an existing --out-wav audio file."
        )

    lang_arg = language.strip() if language else None
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        fw_py = _discover_faster_whisper_python()
        if not fw_py:
            raise RuntimeError(
                "faster-whisper is not installed in the active Python environment and FW_PYTHON was not found. "
                "Install faster-whisper or pass --word-align json:<path>."
            ) from None
        return _align_words_via_subprocess(
            fw_py,
            lines_out,
            fps,
            wavs=wavs,
            master_wav=master_wav,
            model_size=model_size,
            language=lang_arg,
        )

    model = WhisperModel(model_size, device="auto", compute_type="default")
    by_line: dict[int, list[dict[str, Any]]] = {int(ln["i"]): [] for ln in lines_out}
    if wavs and len(wavs) == len(lines_out):
        for ln, wav_path in zip(lines_out, wavs):
            segments, _info = model.transcribe(str(wav_path), word_timestamps=True, language=lang_arg)
            ln_start = float(ln["start"])
            ln_end = float(ln["end"])
            words: list[dict[str, Any]] = []
            for seg in segments:
                for w in getattr(seg, "words", None) or []:
                    norm = _normalize_word_entry(
                        {"word": w.word, "start": w.start, "end": w.end},
                        offset_sec=ln_start,
                        fps=fps,
                        clamp_bounds=(ln_start, ln_end),
                    )
                    if norm is not None:
                        words.append(norm)
            by_line[int(ln["i"])] = words
        return by_line

    assert master_wav is not None
    segments, _info = model.transcribe(str(master_wav), word_timestamps=True, language=lang_arg)
    raw_words: list[dict[str, Any]] = []
    for seg in segments:
        for w in getattr(seg, "words", None) or []:
            raw_words.append({"word": w.word, "start": float(w.start), "end": float(w.end)})
    return _assign_master_words_to_lines(raw_words, lines_out, fps)


def _align_words_via_subprocess(
    fw_python: str,
    lines_out: list[dict[str, Any]],
    fps: int,
    *,
    wavs: list[Path] | None,
    master_wav: Path | None,
    model_size: str,
    language: str | None,
) -> dict[int, list[dict[str, Any]]]:
    worker_code = """
import json, sys
from faster_whisper import WhisperModel
req = json.loads(sys.stdin.read())
model = WhisperModel(req["model"], device="auto", compute_type="default")
lang = req.get("language") or None
out = {"mode": req["mode"], "items": {}}
if req["mode"] == "per_line":
    for line_i, wav_p in req["wavs"]:
        segs, _ = model.transcribe(wav_p, word_timestamps=True, language=lang)
        ws = []
        for s in segs:
            for w in (getattr(s, "words", None) or []):
                ws.append({"word": w.word, "start": float(w.start), "end": float(w.end)})
        out["items"][str(line_i)] = ws
else:
    segs, _ = model.transcribe(req["master_wav"], word_timestamps=True, language=lang)
    ws = []
    for s in segs:
        for w in (getattr(s, "words", None) or []):
            ws.append({"word": w.word, "start": float(w.start), "end": float(w.end)})
    out["words"] = ws
sys.stdout.write(json.dumps(out, ensure_ascii=False))
"""
    req: dict[str, Any] = {"model": model_size, "language": language}
    if wavs and len(wavs) == len(lines_out):
        req["mode"] = "per_line"
        req["wavs"] = [[int(ln["i"]), str(w)] for ln, w in zip(lines_out, wavs)]
    else:
        req["mode"] = "master"
        req["master_wav"] = str(master_wav)

    proc = subprocess.run(
        [fw_python, "-c", worker_code],
        input=json.dumps(req, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    resp = json.loads(proc.stdout)
    if resp.get("mode") == "per_line":
        by_line: dict[int, list[dict[str, Any]]] = {int(ln["i"]): [] for ln in lines_out}
        for ln in lines_out:
            li = int(ln["i"])
            ln_start = float(ln["start"])
            ln_end = float(ln["end"])
            norm_list: list[dict[str, Any]] = []
            for raw in resp.get("items", {}).get(str(li), []):
                norm = _normalize_word_entry(
                    raw,
                    offset_sec=ln_start,
                    fps=fps,
                    clamp_bounds=(ln_start, ln_end),
                )
                if norm is not None:
                    norm_list.append(norm)
            by_line[li] = norm_list
        return by_line
    return _assign_master_words_to_lines(list(resp.get("words") or []), lines_out, fps)


def build_timeline_data(
    meta: dict[str, Any],
    *,
    wav_dir: Path | None = None,
    out_wav: Path | None = None,
    fps: int = 30,
    max_sub_len: int = 16,
    provisional: bool = False,
    word_align: str = "none",
    whisper_model: str = "small",
    whisper_language: str | None = None,
) -> dict[str, Any]:
    """Build breathing-pace timeline dictionary (and optionally stitch voice WAV + align words)."""
    entries = list(meta["lines"])
    resolved_fps = int(meta.get("fps", fps))
    lead = float(meta.get("lead", 0.12))
    gap = float(meta.get("gap", 0.24))
    tail = float(meta.get("tail", 2.10))
    manual_splits = {int(k): list(v) for k, v in (meta.get("manual_splits") or {}).items()}

    wavs: list[Path] = []
    audio_ready = False
    if not provisional and wav_dir is not None:
        wavs = [wav_dir / f"{i:03d}.wav" for i in range(1, len(entries) + 1)]
        missing = [w.name for w in wavs if not w.exists()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} WAV files, first few: {missing[:5]}")
        audio_ready = True

    t = lead
    lines_out: list[dict[str, Any]] = []
    gaps_out: list[dict[str, Any]] = []
    ffmpeg_inputs: list[str] = []
    ffmpeg_filters: list[str] = []

    for idx, entry in enumerate(entries, 1):
        sub_txt = str(entry["sub"])
        extra = float(entry.get("gap_before", 0.0))
        if extra > 0:
            g_start = round(t, 3)
            g_end = round(t + extra, 3)
            gaps_out.append(
                {
                    "beforeLine": idx,
                    "shot": entry["shot"],
                    "label": entry.get("gap_label", ""),
                    "start": g_start,
                    "end": g_end,
                    "startFrame": round(g_start * resolved_fps),
                    "endFrame": round(g_end * resolved_fps),
                }
            )
            t += extra

        dur = probe_duration(wavs[idx - 1]) if audio_ready else estimate_duration(sub_txt)
        start = round(t, 3)
        end = round(t + dur, 3)
        lines_out.append(
            {
                "i": idx,
                "shot": entry["shot"],
                "act": entry.get("act", 1),
                "sub": sub_txt,
                "tts": str(entry.get("tts") or sub_txt),
                "start": start,
                "end": end,
                "startFrame": round(start * resolved_fps),
                "endFrame": round(end * resolved_fps),
            }
        )
        if audio_ready:
            ffmpeg_inputs += ["-i", str(wavs[idx - 1])]
            ffmpeg_filters.append(f"[{idx - 1}]aresample=48000,adelay={round(start * 1000)}:all=1[a{idx}]")
        t += dur + gap

    total_sec = round(t - gap + tail, 3)
    total_frames = round(total_sec * resolved_fps)

    shot_order: list[str] = []
    shot_lines: dict[str, list[dict[str, Any]]] = {}
    for ln in lines_out:
        sid = str(ln["shot"])
        if sid not in shot_lines:
            shot_order.append(sid)
            shot_lines[sid] = []
        shot_lines[sid].append(ln)

    shots_out: list[dict[str, Any]] = []
    pre_roll_f = max(1, round(resolved_fps * 0.10))
    for pos, sid in enumerate(shot_order):
        lns = shot_lines[sid]
        first_i = int(lns[0]["i"])
        matching_gap = next((g for g in gaps_out if g["beforeLine"] == first_i), None)
        if pos == 0:
            s_frame = 0
        elif matching_gap:
            s_frame = int(matching_gap["startFrame"])
        else:
            s_frame = max(0, int(lns[0]["startFrame"]) - pre_roll_f)
        shots_out.append(
            {
                "shot": sid,
                "act": lns[0]["act"],
                "startFrame": s_frame,
                "endFrame": total_frames,
                "durationFrames": 0,
                "lineIndices": [int(x["i"]) for x in lns],
            }
        )

    for pos in range(len(shots_out)):
        end_f = shots_out[pos + 1]["startFrame"] if pos + 1 < len(shots_out) else total_frames
        shots_out[pos]["endFrame"] = end_f
        shots_out[pos]["durationFrames"] = max(1, end_f - shots_out[pos]["startFrame"])

    act_nums = sorted({int(s["act"]) for s in shots_out})
    acts_out = []
    for act_num in act_nums:
        act_shots = [s for s in shots_out if int(s["act"]) == act_num]
        acts_out.append(
            {
                "act": act_num,
                "startFrame": act_shots[0]["startFrame"],
                "endFrame": act_shots[-1]["endFrame"],
                "durationFrames": act_shots[-1]["endFrame"] - act_shots[0]["startFrame"],
            }
        )

    subtitle_cues = build_subtitle_cues(lines_out, manual_splits=manual_splits, max_len=max_sub_len)

    if audio_ready and out_wav is not None:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        mix = "".join(f"[a{k}]" for k in range(1, len(wavs) + 1))
        ffmpeg_filters.append(
            f"{mix}amix=inputs={len(wavs)}:normalize=0,highpass=f=75,loudnorm=I=-14.2:TP=-1.5:LRA=11,apad=whole_dur={total_sec:.3f}[out]"
        )
        fc_path = out_wav.with_suffix(".fc.txt")
        fc_path.write_text(";\n".join(ffmpeg_filters), encoding="utf-8")
        try:
            subprocess.check_call(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    *ffmpeg_inputs,
                    "-filter_complex_script",
                    str(fc_path),
                    "-map",
                    "[out]",
                    "-ac",
                    "1",
                    "-ar",
                    "48000",
                    "-c:a",
                    "pcm_s16le",
                    str(out_wav),
                ]
            )
        finally:
            fc_path.unlink(missing_ok=True)

    # Optional word-level alignment (keeps default --word-align none fast and backward compatible)
    align_spec = (word_align or "none").strip()
    if align_spec and align_spec.lower() != "none":
        if align_spec.lower().startswith("json:"):
            align_path = Path(align_spec[5:].strip())
            word_map = load_word_alignments_json(align_path, lines_out, resolved_fps)
        elif align_spec.lower() == "faster-whisper":
            word_map = align_words_faster_whisper(
                lines_out,
                resolved_fps,
                wavs=wavs if audio_ready else None,
                master_wav=out_wav,
                model_size=whisper_model,
                language=whisper_language,
            )
        else:
            raise ValueError(
                f"Unsupported --word-align value: {align_spec!r}. Use 'none', 'json:<path>', or 'faster-whisper'."
            )
        for ln in lines_out:
            ln["words"] = word_map.get(int(ln["i"]), [])

    return {
        "version": str(meta.get("version") or "kit_v1"),
        "fps": resolved_fps,
        "audioReady": audio_ready,
        "totalSeconds": total_sec,
        "totalFrames": total_frames,
        "acts": acts_out,
        "shots": shots_out,
        "gaps": gaps_out,
        "lines": lines_out,
        "subtitleCues": subtitle_cues,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build breathing-pace timeline JSON and stitched voice WAV.")
    ap.add_argument(
        "--meta",
        required=True,
        help="Script metadata JSON (`lines`, `lead`, `gap`, `tail`, optional `manual_splits`).",
    )
    ap.add_argument("--wav-dir", default="", help="Directory containing 001.wav..NNN.wav.")
    ap.add_argument("--out-json", required=True, help="Destination timeline.json path.")
    ap.add_argument(
        "--out-wav",
        default="",
        help="Destination stitched voice.wav path (used when not --provisional).",
    )
    ap.add_argument("--fps", type=int, default=30, help="Timeline frame rate (default: 30).")
    ap.add_argument("--max-sub-len", type=int, default=16)
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument(
        "--word-align",
        default="none",
        help="Optional word timestamp alignment mode: 'none' (default), 'json:<path>', or 'faster-whisper'.",
    )
    ap.add_argument(
        "--whisper-model",
        default="small",
        help="Model size when --word-align faster-whisper is used (default: small).",
    )
    ap.add_argument(
        "--whisper-language",
        default="",
        help="Optional language code for faster-whisper (e.g. zh, en).",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    try:
        timeline = build_timeline_data(
            meta,
            wav_dir=Path(args.wav_dir) if args.wav_dir else None,
            out_wav=Path(args.out_wav) if args.out_wav else None,
            fps=args.fps,
            max_sub_len=args.max_sub_len,
            provisional=args.provisional,
            word_align=args.word_align,
            whisper_model=args.whisper_model,
            whisper_language=args.whisper_language or None,
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    subtitle_cues = timeline["subtitleCues"]
    max_cue = max((c["visualLen"] for c in subtitle_cues), default=0)
    word_count = sum(len(ln.get("words") or []) for ln in timeline["lines"])
    word_note = f" | words={word_count}" if word_count else ""
    print(
        f"Wrote {out_json} | fps={timeline['fps']} | total={timeline['totalSeconds']:.2f}s "
        f"({timeline['totalFrames']}f) | cues={len(subtitle_cues)} (maxLen={max_cue}){word_note}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
