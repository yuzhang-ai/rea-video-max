"""Narrow-scope English & proper-noun OCR lexicon extraction and ±5s post-ASR correction.

Design guardrails (strictly enforced):
1. English words & proper nouns ONLY — never alters Chinese characters or Chinese homophones.
2. Strict time window: post-ASR alignment uses ONLY OCR terms appearing within ±window_s (default 5.0s).
3. Conservative matching: combines spelling, English phonetic equivalence, consonant skeleton, and
   surrounding Chinese context overlap; protects exact in-window matches and short acronyms.
4. Full auditability: preserves original words, marks edits with `〔工具纠偏，原词：...〕`, and
   writes structured JSON + Markdown audit tables (`时间 | 原词 | 改为 | 依据`).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from video_rea_studio.analyzer import is_douyin_ui_sidebar_cue
from video_rea_studio.rhythm_engine import deduplicate_text_events, format_mmss

_CHUNK_RE = re.compile(r"[A-Za-z0-9._/\\-]+")
_LATIN_OCR_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)*(?![A-Za-z0-9])")
_SPOKEN_EN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_JSON_SNIPPET_RE = re.compile(r'\{["\']|\":\"|:\s*\d+\.\d+,')
_CODE_EXPR_RE = re.compile(r"<\{|\bconst\s*[A-Za-z]|=>|:\s*number\b|:\s*string\b")
_HEX_HASH_RE = re.compile(r"^(?=.*\d)[0-9a-f]{5,}$", re.IGNORECASE)
_SHORT_ID_RE = re.compile(r"^[a-zA-Z]{1,2}\d{1,3}$")
_DASH_NUM_ID_RE = re.compile(r"^[a-z]{1,4}-\d{1,4}$", re.IGNORECASE)
_CSS_UNIT_RE = re.compile(r"^\d+(?:px|em|rem|vh|vw|ms|fr)$", re.IGNORECASE)
_CAMEL_VAR_RE = re.compile(r"^[a-z]{2,}[A-Z][a-zA-Z0-9]*$")

# Standard short acronyms that should never be fuzzily rewritten by OCR alignment.
_PROTECTED_ACRONYMS: frozenset[str] = frozenset(
    {
        "ai",
        "ip",
        "ui",
        "ux",
        "os",
        "vr",
        "ar",
        "xr",
        "pr",
        "qa",
        "pm",
        "hr",
        "ok",
        "vs",
        "tv",
        "pc",
        "id",
        "db",
        "io",
        "ml",
        "dl",
        "cv",
        "3d",
        "2d",
        "4k",
        "hd",
        "url",
        "api",
        "sdk",
        "cli",
        "gpu",
        "cpu",
        "llm",
        "bgm",
        "sfx",
        "ocr",
        "asr",
        "fps",
        "obs",
        "ppt",
        "pdf",
        "csv",
        "sql",
        "css",
        "dom",
        "svg",
        "png",
        "jpg",
        "mp4",
        "wav",
    }
)

# Common English stopwords, CSS/HTML/JS/shell syntax noise, and generic folder/UI words.
_OCR_NOISE_WORDS: frozenset[str] = frozenset(
    {
        # Common English function words
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "into",
        "your",
        "same",
        "different",
        "some",
        "more",
        "less",
        "only",
        "just",
        "also",
        "very",
        "here",
        "there",
        "then",
        "than",
        "when",
        "what",
        "where",
        "which",
        "while",
        "about",
        "after",
        "before",
        "other",
        "new",
        "old",
        "all",
        "any",
        "not",
        "but",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "can",
        "will",
        "one",
        "two",
        "out",
        "off",
        "now",
        "use",
        "get",
        "set",
        "run",
        "add",
        "log",
        # Short 2-letter function words / noise
        "on",
        "up",
        "in",
        "to",
        "of",
        "at",
        "by",
        "or",
        "is",
        "it",
        "as",
        "an",
        "if",
        "be",
        "do",
        "no",
        "so",
        "we",
        "he",
        "me",
        "my",
        "us",
        "go",
        "ha",
        "el",
        "fr",
        "fs",
        "rx",
        "dx",
        "dy",
        "wc",
        # CSS / HTML / JS / TS / HUD / CLI syntax noise
        "rec",
        "rec00",
        "px",
        "div",
        "divstyle",
        "divkey",
        "span",
        "const",
        "let",
        "var",
        "return",
        "export",
        "import",
        "default",
        "function",
        "class",
        "null",
        "undefined",
        "true",
        "false",
        "number",
        "string",
        "boolean",
        "void",
        "style",
        "position",
        "absolute",
        "relative",
        "fixed",
        "left",
        "top",
        "right",
        "bottom",
        "width",
        "height",
        "padding",
        "margin",
        "color",
        "background",
        "border",
        "overflow",
        "opacity",
        "filter",
        "rgba",
        "rgb",
        "font",
        "flex",
        "grid",
        "auto",
        "none",
        "center",
        "hidden",
        "block",
        "inline",
        "scale",
        "transform",
        "start",
        "end",
        "cur",
        "dur",
        "blur",
        "prog",
        "mix",
        "low",
        "medium",
        "high",
        "max",
        "min",
        "zsh",
        "bash",
        "tree",
        "oneline",
        "feat",
        "fix",
        "chore",
        "docs",
        "refactor",
        "test",
        "assets",
        "fonts",
        "props",
        "scripts",
        "template",
        "references",
        "standards",
        "library",
        "effects",
        "skills",
        "license",
        "mit",
        "readme",
        "md",
        "ts",
        "tsx",
        "js",
        "jsx",
        "py",
        "json",
        "yaml",
        "yml",
        "toml",
        "sh",
        "dsh",
        "head1",
        "head2",
        "item",
        "key",
        "val",
        "idx",
        "src",
        "dst",
        "tmp",
        "err",
        "msg",
        "dir",
        "file",
        "fc",
        "sfx",
        "text",
        "main",
        "make",
        "projects",
        "check",
        "voice",
        "rules",
        "plan",
        "design",
        "script",
        "research",
        "feedback",
        "evidence",
        "rendered",
        "fps",
        "khz",
    }
)


def load_ocr_events_for_lexicon(run_dir: Path) -> list[dict[str, Any]]:
    """Load cleaned OCR events from a Video-REA-Studio run directory (or single OCR file)."""
    raw_events: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()

    filter_ui = False
    ap_path = run_dir / "asset_pack.json"
    asset_pack: dict[str, Any] = {}
    if ap_path.is_file():
        asset_pack = json.loads(ap_path.read_text(encoding="utf-8"))
        ingest = asset_pack.get("ingest") or {}
        filter_ui = bool(
            ingest.get("cropped")
            or ingest.get("is_screen_recording_ui")
            or (int(ingest.get("work_height") or 0) > int(ingest.get("work_width") or 0))
        )

    def _add(item: dict[str, Any]) -> None:
        txt = str(item.get("text") or "").strip()
        if not txt:
            return
        bbox = item.get("bbox_median") or item.get("bbox")
        if filter_ui and is_douyin_ui_sidebar_cue(bbox, txt):
            return
        raw_t0 = item.get("t0") if item.get("t0") is not None else item.get("start")
        raw_t1 = item.get("t1") if item.get("t1") is not None else item.get("end")
        t0 = round(float(raw_t0 if isinstance(raw_t0, (int, float, str)) else 0.0), 2)
        t1 = round(float(raw_t1 if isinstance(raw_t1, (int, float, str)) else t0), 2)
        key = (txt.lower(), round(t0, 1))
        if key in seen:
            return
        seen.add(key)
        raw_events.append(
            {
                "t0": t0,
                "t1": max(t0, t1),
                "text": txt,
                "kind": str(item.get("kind") or "label"),
                "kind_zh": str(item.get("kind_zh") or "文字标注"),
                "band": str(item.get("band") or "middle"),
                "bbox": bbox,
                "shot": item.get("shot"),
                "conf": float(item.get("conf") or 1.0),
            }
        )

    # 1. Native rea-video timeline
    tl_path = run_dir / "rea" / "packaging" / "timeline.json"
    if tl_path.is_file():
        tl_data = json.loads(tl_path.read_text(encoding="utf-8"))
        if isinstance(tl_data, dict):
            for item in tl_data.get("text") or []:
                if isinstance(item, dict):
                    _add(item)

    # 2. Sampled OCR file
    sampled_path = run_dir / "sampled_ocr.json"
    if sampled_path.is_file():
        sampled = json.loads(sampled_path.read_text(encoding="utf-8"))
        if isinstance(sampled, dict):
            for item in sampled.get("text_cues") or []:
                if isinstance(item, dict):
                    _add(item)

    # 3. Breakdown / asset_pack cues
    bd_path = run_dir / "rea" / "breakdown.json"
    if bd_path.is_file():
        bd = json.loads(bd_path.read_text(encoding="utf-8"))
        for item in (bd.get("packaging") or {}).get("text_cues") or []:
            if isinstance(item, dict):
                _add(item)

    for item in (asset_pack.get("packaging_pack") or {}).get("text_cues") or []:
        if isinstance(item, dict):
            _add(item)

    deduped, _ = deduplicate_text_events(raw_events)
    return deduped


def _is_noise_ocr_token(tok: str, *, for_hotwords: bool = False) -> bool:
    """Return True when an OCR Latin token is code syntax, hash, ID, or stopword noise."""
    if not tok or len(tok) < 2 or len(tok) > 28:
        return True
    low = tok.lower()
    if low in _OCR_NOISE_WORDS:
        return True
    if _HEX_HASH_RE.match(tok) or _SHORT_ID_RE.match(tok) or _DASH_NUM_ID_RE.match(tok) or _CSS_UNIT_RE.match(tok):
        return True
    if any(ch.isdigit() for ch in tok):
        # Allow brand names ending with a short digit (e.g. GPT4, Web3) only if mostly letters
        letters = sum(ch.isalpha() for ch in tok)
        if letters < 3:
            return True
    if for_hotwords and _CAMEL_VAR_RE.match(tok):
        return True
    # Reject 2-letter lowercase tokens (mostly OCR debris or particles)
    return bool(len(tok) == 2 and not tok.isupper())


def _iter_clean_ocr_tokens(text: str, *, for_hotwords: bool = False) -> list[str]:
    """Extract clean English/proper-noun candidate tokens from a single OCR text snippet."""
    if for_hotwords and (_JSON_SNIPPET_RE.search(text) or _CODE_EXPR_RE.search(text)):
        return []
    out: list[str] = []
    seen_low: set[str] = set()
    for chunk in _CHUNK_RE.findall(text):
        # Skip filesystem paths (e.g. `library/standards/04-motion.md`, `sfx/swoosh.wav`, `research/`)
        if "/" in chunk or "\\" in chunk:
            continue
        for raw in _LATIN_OCR_RE.findall(chunk):
            cleaned = raw.strip(".-_")
            if not cleaned:
                continue
            # Skip filenames with extensions like `swoosh.wav`, `SCRIPT.md`, `index.tsx`
            if (
                for_hotwords
                and re.search(
                    r"\.(?:wav|mp3|mp4|png|jpg|json|ts|tsx|js|jsx|py|css|html|sh|txt|md)$", cleaned, re.IGNORECASE
                )
                and cleaned.lower() not in {"skill.md", "agents.md"}
            ):
                continue
            # Split dot/hyphen compound tokens (e.g. React.FC -> React, claude-opus-5-5 -> claude, opus)
            parts: list[str] = []
            if "." in cleaned or "-" in cleaned:
                if cleaned.lower() in {"skill.md", "agents.md"}:
                    parts.append(cleaned)
                for seg in re.split(r"[.-]+", cleaned):
                    if seg and seg[0].isalpha():
                        parts.append(seg)
            else:
                parts.append(cleaned)

            for tok in parts:
                if _is_noise_ocr_token(tok, for_hotwords=for_hotwords):
                    continue
                low = tok.lower()
                if low not in seen_low:
                    seen_low.add(low)
                    out.append(tok)
    return out


def extract_ocr_english_terms(
    text_events: list[dict[str, Any]],
    *,
    max_terms: int = 30,
) -> list[dict[str, Any]]:
    """Extract ranked English & proper-noun terms from OCR events for `--ocr-hotwords`.

    Prioritizes terms appearing inside Chinese+English mixed subtitles/captions and clean
    capitalized/acronym brand or technical names, while suppressing CSS/code/OCR-typo noise.
    """
    if not text_events or max_terms <= 0:
        return []

    stats: dict[str, dict[str, Any]] = {}
    case_votes: dict[str, Counter[str]] = defaultdict(Counter)

    for ev in text_events:
        txt = str(ev.get("text") or "").strip()
        if not txt:
            continue
        conf = float(ev.get("conf") or 1.0)
        if conf < 0.70:
            continue
        has_zh = bool(_HAS_CJK_RE.search(txt))
        kind = str(ev.get("kind") or "label")
        is_prominent = kind in ("subtitle", "title", "callout")

        for tok in _iter_clean_ocr_tokens(txt, for_hotwords=True):
            # For hotwords, require either capitalized/acronym shape or Chinese-mixed sentence context
            is_proper_shape = tok[0].isupper() or tok.isupper()
            if not is_proper_shape and not has_zh:
                continue
            low = tok.lower()
            case_votes[low][tok] += 2 if is_proper_shape else 1
            rec = stats.setdefault(
                low,
                {
                    "count": 0,
                    "mixed_zh_count": 0,
                    "prominent_count": 0,
                    "proper_count": 0,
                    "first_t": float(ev.get("t0") or 0.0),
                    "sample_text": txt,
                },
            )
            rec["count"] += 1
            if has_zh:
                rec["mixed_zh_count"] += 1
                # Prefer a Chinese-mixed caption as the clearest sample
                if not _HAS_CJK_RE.search(str(rec["sample_text"])):
                    rec["sample_text"] = txt
            if is_prominent:
                rec["prominent_count"] += 1
            if is_proper_shape:
                rec["proper_count"] += 1

    ranked: list[dict[str, Any]] = []
    for low, rec in stats.items():
        # Skip single-occurrence lowercase tokens unless strongly embedded in Chinese captions
        if rec["proper_count"] == 0 and rec["mixed_zh_count"] < 1:
            continue
        # Pick the highest-voted casing (preferring capitalized / acronym forms)
        canonical = case_votes[low].most_common(1)[0][0]
        if canonical.islower() and rec["mixed_zh_count"] > 0:
            canonical = canonical.capitalize()
        score = (
            rec["mixed_zh_count"] * 4.0
            + rec["prominent_count"] * 1.8
            + min(rec["count"], 12) * 1.0
            + (1.5 if rec["proper_count"] > 0 else 0.0)
        )
        ranked.append(
            {
                "term": canonical,
                "score": round(score, 2),
                "count": rec["count"],
                "mixed_zh_count": rec["mixed_zh_count"],
                "first_t": round(rec["first_t"], 2),
                "sample_text": rec["sample_text"][:60],
            }
        )

    ranked.sort(key=lambda item: (-item["score"], -item["count"], item["first_t"], item["term"]))

    # Deduplicate single-character OCR typo variants (e.g. VibaMotion vs VibeMotion, Reaci vs React)
    selected: list[dict[str, Any]] = []
    selected_lows: list[tuple[str, int]] = []
    for cand in ranked:
        low = str(cand["term"]).lower()
        is_ocr_typo = False
        for prev_low, prev_cnt in selected_lows:
            if len(low) >= 4 and len(prev_low) >= 4 and abs(len(low) - len(prev_low)) <= 1:
                sim = SequenceMatcher(None, low, prev_low).ratio()
                if sim >= 0.80 and int(cand["count"]) <= max(2, prev_cnt // 3):
                    is_ocr_typo = True
                    break
        if is_ocr_typo:
            continue
        selected.append(cand)
        selected_lows.append((low, int(cand["count"])))
        if len(selected) >= max_terms:
            break

    return selected


# ---------------------------------------------------------------------------
# English phonetic + spelling + context similarity for ±5s post-ASR correction
# ---------------------------------------------------------------------------


def _phonetic_norm(word: str) -> str:
    """Lightweight dependency-free English phonetic normalizer for ASR confusion matching."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    rules = (
        ("tch", "C"),
        ("dge", "j"),
        ("ph", "f"),
        ("ck", "k"),
        ("qu", "kw"),
        ("sh", "S"),
        ("ch", "C"),
        ("th", "T"),
        ("wh", "w"),
        ("kn", "n"),
        ("wr", "r"),
        ("gh", ""),
        ("x", "ks"),
        ("ce", "se"),
        ("ci", "si"),
        ("cy", "sy"),
        ("c", "k"),
        ("ee", "i"),
        ("ea", "i"),
        ("ie", "i"),
        ("ei", "i"),
        ("ey", "i"),
        ("e", "i"),
        ("oo", "u"),
        ("ou", "u"),
        ("ow", "u"),
        ("au", "o"),
        ("aw", "o"),
        ("ai", "a"),
        ("ay", "a"),
    )
    for src, dst in rules:
        w = w.replace(src, dst)
    # Strip silent trailing e (mapped to i above) when preceded by a consonant in len>3 words
    if len(w) > 3 and w.endswith("i") and w[-2] not in "aeiou":
        w = w[:-1]
    # Collapse repeated adjacent letters
    collapsed: list[str] = []
    for ch in w:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    return "".join(collapsed)


def _consonant_skeleton(word: str) -> str:
    """Voicing-invariant consonant skeleton (groups g/k, d/t, b/p, v/f, z/s)."""
    pn = _phonetic_norm(word)
    voice_map = {
        "g": "K",
        "k": "K",
        "q": "K",
        "d": "T",
        "t": "T",
        "b": "P",
        "p": "P",
        "v": "F",
        "f": "F",
        "z": "S",
        "s": "S",
    }
    vowels = set("aeiouAEIOU")
    skel: list[str] = []
    for ch in pn:
        if ch in vowels:
            continue
        mapped = voice_map.get(ch, ch.upper())
        if not skel or skel[-1] != mapped:
            skel.append(mapped)
    return "".join(skel)


def _phonetic_initial_class(word: str) -> str:
    pn = _phonetic_norm(word)
    if not pn:
        return ""
    ch = pn[0]
    if ch in "aeiouAEIOU":
        return "V"
    voice_map = {
        "g": "K",
        "k": "K",
        "d": "T",
        "t": "T",
        "b": "P",
        "p": "P",
        "v": "F",
        "f": "F",
        "z": "S",
        "s": "S",
    }
    return voice_map.get(ch, ch.upper())


def _surrounding_cjk_context_overlap(seg_text: str, span_start: int, span_end: int, ocr_text: str) -> float:
    """Measure overlap of immediate Chinese context around the English token with an OCR line."""
    if not _HAS_CJK_RE.search(ocr_text):
        return 0.0
    left_cjk = "".join(_HAS_CJK_RE.findall(seg_text[max(0, span_start - 6) : span_start]))[-4:]
    right_cjk = "".join(_HAS_CJK_RE.findall(seg_text[span_end : min(len(seg_text), span_end + 6)]))[:4]
    ctx = left_cjk + right_cjk
    if len(ctx) < 2:
        return 0.0
    ocr_cjk = "".join(_HAS_CJK_RE.findall(ocr_text))
    if not ocr_cjk:
        return 0.0
    # Count matching contiguous 2-char bigrams + individual chars (bigrams weight strongly)
    hits = 0.0
    total = 0.0
    for side in (left_cjk, right_cjk):
        if len(side) >= 2:
            for i in range(len(side) - 1):
                bg = side[i : i + 2]
                total += 1.0
                if bg in ocr_cjk:
                    hits += 1.0
        elif len(side) == 1:
            total += 0.5
            if side in ocr_cjk:
                hits += 0.5
    if total <= 0.0:
        return 0.0
    return round(min(1.0, hits / total), 3)


def _score_english_match(
    spoken: str,
    candidate: str,
    seg_text: str,
    span_start: int,
    span_end: int,
    ocr_text: str,
) -> dict[str, float]:
    """Compute combined spelling + phonetic + consonant + Chinese-context similarity."""
    s_low = re.sub(r"[^a-z0-9]", "", spoken.lower())
    c_low = re.sub(r"[^a-z0-9]", "", candidate.lower())
    if not s_low or not c_low or s_low == c_low:
        return {"eligible": 0.0, "total": 0.0, "base": 0.0, "spell": 0.0, "phon": 0.0, "cons": 0.0, "ctx": 0.0}

    len_ratio = min(len(s_low), len(c_low)) / max(len(s_low), len(c_low))
    if len_ratio < 0.50:
        return {"eligible": 0.0, "total": 0.0, "base": 0.0, "spell": 0.0, "phon": 0.0, "cons": 0.0, "ctx": 0.0}

    spell_sim = SequenceMatcher(None, s_low, c_low).ratio()
    p_s = _phonetic_norm(s_low)
    p_c = _phonetic_norm(c_low)
    phon_sim = SequenceMatcher(None, p_s, p_c).ratio() if p_s and p_c else 0.0

    k_s = _consonant_skeleton(s_low)
    k_c = _consonant_skeleton(c_low)
    if k_s and k_c and min(len(k_s), len(k_c)) >= 1:
        cons_sim = SequenceMatcher(None, k_s, k_c).ratio()
    else:
        cons_sim = phon_sim

    ctx_sim = _surrounding_cjk_context_overlap(seg_text, span_start, span_end, ocr_text)

    same_init = _phonetic_initial_class(s_low) == _phonetic_initial_class(c_low)
    # Require phonetic initial compatibility unless spelling or Chinese context is very strong
    if not same_init and spell_sim < 0.65 and not (ctx_sim >= 0.50 and phon_sim >= 0.50):
        return {
            "eligible": 0.0,
            "total": 0.0,
            "base": 0.0,
            "spell": round(spell_sim, 3),
            "phon": round(phon_sim, 3),
            "cons": round(cons_sim, 3),
            "ctx": round(ctx_sim, 3),
        }

    base_sim = 0.35 * spell_sim + 0.40 * phon_sim + 0.25 * cons_sim
    total = base_sim + 0.22 * ctx_sim

    # Strict decision rule: strong standalone phonetic/spelling OR moderate phonetic + strong screen context
    eligible = (base_sim >= 0.66) or (base_sim >= 0.48 and ctx_sim >= 0.45)
    return {
        "eligible": 1.0 if eligible else 0.0,
        "total": round(total, 3),
        "base": round(base_sim, 3),
        "spell": round(spell_sim, 3),
        "phon": round(phon_sim, 3),
        "cons": round(cons_sim, 3),
        "ctx": round(ctx_sim, 3),
    }


def _locate_token_time(seg: dict[str, Any], token_text: str) -> tuple[float, float]:
    """Use word-level timestamps inside the segment when available, falling back to segment bounds."""
    s0 = float(seg.get("start") or 0.0)
    s1 = max(s0, float(seg.get("end") or s0))
    words = seg.get("words") or []
    t_low = token_text.lower()
    for w in words:
        w_txt = str(w.get("word") or "").strip().lower()
        if w_txt and (t_low in w_txt or w_txt in t_low):
            w0 = float(w.get("start") or s0)
            w1 = max(w0, float(w.get("end") or w0))
            return w0, w1
    return s0, s1


def _collect_window_ocr_candidates(
    text_events: list[dict[str, Any]],
    t0: float,
    t1: float,
    window_s: float,
) -> tuple[set[str], set[str], dict[str, list[dict[str, Any]]]]:
    """Gather exact lowercase tokens, CamelCase sub-part protections, and candidate metadata."""
    lo = t0 - window_s
    hi = t1 + window_s
    full_exact_lows: set[str] = set()
    subpart_exact_lows: set[str] = set()
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ev in text_events:
        ev_t0 = float(ev.get("t0") or 0.0)
        ev_t1 = max(ev_t0, float(ev.get("t1") or ev_t0))
        if ev_t0 > hi or ev_t1 < lo:
            continue
        conf = float(ev.get("conf") or 1.0)
        if conf < 0.70:
            continue
        txt = str(ev.get("text") or "").strip()
        if not txt:
            continue
        has_zh = bool(_HAS_CJK_RE.search(txt))
        for tok in _iter_clean_ocr_tokens(txt, for_hotwords=False):
            low = tok.lower()
            full_exact_lows.add(low)
            subpart_exact_lows.add(low)
            # Register CamelCase parts as single-word protections (e.g. VibeMotion protects Vibe & Motion)
            for sub in re.findall(r"[A-Z][a-z]+|[A-Z]+(?=[A-Z][a-z]|$)", tok):
                if len(sub) >= 3:
                    subpart_exact_lows.add(sub.lower())
            # Require proper-case/acronym shape or Chinese-mixed caption context for correction targets
            if not (tok[0].isupper() or tok.isupper() or has_zh):
                continue
            candidates[low].append(
                {
                    "term": tok,
                    "t0": ev_t0,
                    "t1": ev_t1,
                    "text": txt,
                    "has_zh": has_zh,
                    "dist_s": min(abs(ev_t0 - t0), abs(ev_t1 - t1), abs(0.5 * (ev_t0 + ev_t1) - 0.5 * (t0 + t1))),
                }
            )
    return full_exact_lows, subpart_exact_lows, candidates


def correct_transcript_with_ocr(
    segments: list[dict[str, Any]],
    text_events: list[dict[str, Any]],
    *,
    window_s: float = 5.0,
) -> dict[str, Any]:
    """Correct mis-transcribed English/proper-noun tokens using ±window_s on-screen OCR.

    Strictly refuses to touch Chinese characters or short acronyms, preserves every original word,
    annotates edits with `〔工具纠偏，原词：...〕`, and emits a complete audit trail.
    """
    corrected_segments: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for seg in segments:
        orig_text = str(seg.get("text") or "")
        s0 = float(seg.get("start") or 0.0)
        s1 = max(s0, float(seg.get("end") or s0))

        matches = list(_SPOKEN_EN_RE.finditer(orig_text))
        if not matches or not text_events:
            seg_copy = dict(seg)
            seg_copy["original_text"] = orig_text
            seg_copy["annotated_text"] = orig_text
            seg_copy["ocr_corrections"] = []
            corrected_segments.append(seg_copy)
            continue

        # Collect edits as non-overlapping spans: (start, end, orig_substr, new_term, meta)
        edits: list[tuple[int, int, str, str, dict[str, Any]]] = []
        i = 0
        while i < len(matches):
            m1 = matches[i]
            tok1 = m1.group(0)
            tok1_low = tok1.lower()

            # 1) Check adjacent 2-English-word split (e.g. "Deep Stick" -> "DeepSeek")
            if i + 1 < len(matches):
                m2 = matches[i + 1]
                between = orig_text[m1.end() : m2.start()]
                tok2 = m2.group(0)
                if between in (" ", "-", "") and len(tok1) >= 2 and len(tok2) >= 2:
                    t0, t1 = _locate_token_time(seg, tok1)
                    full_exact, subpart_exact, cand_map = _collect_window_ocr_candidates(
                        text_events, t0, t1, window_s
                    )
                    both_parts_valid = tok1_low in subpart_exact and tok2.lower() in subpart_exact
                    either_full_exact = tok1_low in full_exact or tok2.lower() in full_exact
                    if not both_parts_valid and not either_full_exact:
                        combined_spoken = tok1 + tok2
                        best_pair = _pick_best_candidate(
                            combined_spoken,
                            orig_text,
                            m1.start(),
                            m2.end(),
                            cand_map,
                            min_base=0.72,
                        )
                        if best_pair is not None:
                            orig_span = orig_text[m1.start() : m2.end()]
                            edits.append(
                                (
                                    m1.start(),
                                    m2.end(),
                                    orig_span,
                                    best_pair["term"],
                                    {**best_pair, "time_s": round(t0, 2), "match_kind": "two_word_merge"},
                                )
                            )
                            i += 2
                            continue

            # 2) Single-word English check
            if len(tok1) >= 3 and tok1_low not in _PROTECTED_ACRONYMS:
                t0, t1 = _locate_token_time(seg, tok1)
                _full_exact, subpart_exact, cand_map = _collect_window_ocr_candidates(
                    text_events, t0, t1, window_s
                )
                if tok1_low not in subpart_exact and cand_map:
                    best = _pick_best_candidate(
                        tok1,
                        orig_text,
                        m1.start(),
                        m1.end(),
                        cand_map,
                    )
                    if best is not None and best["term"].lower() != tok1_low:
                        edits.append(
                            (
                                m1.start(),
                                m1.end(),
                                tok1,
                                best["term"],
                                {**best, "time_s": round(t0, 2), "match_kind": "single_word"},
                            )
                        )
            i += 1

        if not edits:
            seg_copy = dict(seg)
            seg_copy["original_text"] = orig_text
            seg_copy["annotated_text"] = orig_text
            seg_copy["ocr_corrections"] = []
            corrected_segments.append(seg_copy)
            continue

        # Rebuild clean & annotated text from left to right
        clean_parts: list[str] = []
        annot_parts: list[str] = []
        seg_corr_list: list[dict[str, Any]] = []
        cursor = 0
        for st, ed, orig_sub, new_term, meta in edits:
            clean_parts.append(orig_text[cursor:st])
            clean_parts.append(new_term)
            annot_parts.append(orig_text[cursor:st])
            annot_parts.append(f"{new_term}〔工具纠偏，原词：{orig_sub}〕")
            cursor = ed

            row = {
                "index": len(audit_rows) + 1,
                "time_s": meta["time_s"],
                "time_label": format_mmss(meta["time_s"]),
                "segment_start": round(s0, 2),
                "segment_end": round(s1, 2),
                "original": orig_sub,
                "corrected": new_term,
                "evidence_time_s": round(float(meta["evidence_t0"]), 2),
                "evidence_time_label": format_mmss(float(meta["evidence_t0"])),
                "evidence_ocr_text": str(meta["evidence_text"]),
                "score": float(meta["total"]),
                "base_sim": float(meta["base"]),
                "context_sim": float(meta["ctx"]),
                "match_kind": str(meta["match_kind"]),
                "original_segment": orig_text,
            }
            audit_rows.append(row)
            seg_corr_list.append(row)

        clean_parts.append(orig_text[cursor:])
        annot_parts.append(orig_text[cursor:])
        clean_text = "".join(clean_parts)
        annot_text = "".join(annot_parts)

        seg_copy = dict(seg)
        seg_copy["original_text"] = orig_text
        seg_copy["text"] = clean_text
        seg_copy["annotated_text"] = annot_text
        seg_copy["ocr_corrections"] = seg_corr_list
        corrected_segments.append(seg_copy)

    clean_full = "\n".join(str(s.get("text") or "").strip() for s in corrected_segments if str(s.get("text") or "").strip())
    annot_full = "\n".join(
        str(s.get("annotated_text") or "").strip()
        for s in corrected_segments
        if str(s.get("annotated_text") or "").strip()
    )
    audit_md = render_ocr_correction_audit_markdown(audit_rows, window_s=window_s)

    return {
        "window_s": window_s,
        "correction_count": len(audit_rows),
        "segments": corrected_segments,
        "corrections": audit_rows,
        "corrected_transcript_text": clean_full,
        "annotated_transcript_text": annot_full,
        "audit_markdown": audit_md,
    }


def _pick_best_candidate(
    spoken: str,
    seg_text: str,
    span_start: int,
    span_end: int,
    cand_map: dict[str, list[dict[str, Any]]],
    *,
    min_base: float | None = None,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for low, occurrences in cand_map.items():
        if low == spoken.lower():
            continue
        # Canonicalize casing from occurrences (prefer capitalized / acronym form)
        term_votes = Counter(str(o["term"]) for o in occurrences)
        canonical = max(
            term_votes.keys(),
            key=lambda t: (1 if (t[0].isupper() or t.isupper()) else 0, term_votes[t]),
        )
        # Evaluate against the occurrence with best context/proximity
        best_occ_score: dict[str, Any] | None = None
        for occ in occurrences:
            sc = _score_english_match(spoken, canonical, seg_text, span_start, span_end, str(occ["text"]))
            if sc["eligible"] < 0.5:
                continue
            if min_base is not None and sc["base"] < min_base:
                continue
            # Slight proximity tie-breaker
            rank_key = (sc["total"], sc["ctx"], sc["base"], -float(occ["dist_s"]))
            if best_occ_score is None or rank_key > best_occ_score["_rank"]:
                best_occ_score = {
                    "term": canonical,
                    "evidence_t0": float(occ["t0"]),
                    "evidence_text": str(occ["text"]),
                    **sc,
                    "_rank": rank_key,
                }
        if best_occ_score is not None and (best is None or best_occ_score["_rank"] > best["_rank"]):
            best = best_occ_score
    if best is not None:
        best.pop("_rank", None)
    return best


def render_ocr_correction_audit_markdown(
    corrections: list[dict[str, Any]],
    *,
    window_s: float = 5.0,
) -> str:
    """Render auditable Markdown table for OCR post-ASR English corrections."""
    lines = [
        f"# 画面 OCR 英文/专有名词后处理纠偏表（时间窗 ±{window_s:.1f}s）",
        "",
        "- 规则：仅纠正英文词与专有名词，不碰中文同音字；仅采纳前后时间窗内画面 OCR 出现过的词；原词全部保留。",
        f"- 本次共纠偏：**{len(corrections)} 处**。",
        "",
    ]
    if not corrections:
        lines.append("本次未触发任何英文/专有名词纠偏。")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| # | 口播时间 | 原词 | 改为 | 依据（画面时间与 OCR 原文） | 匹配度（拼读 / 语境） |",
            "| ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for row in corrections:
        ocr_snip = str(row["evidence_ocr_text"]).replace("|", "｜").replace("\n", " ")[:48]
        lines.append(
            f"| {row['index']} | {row['time_label']} | `{row['original']}` | **`{row['corrected']}`** "
            f"| {row['evidence_time_label']} `「{ocr_snip}」` | {row['base_sim']:.2f} / {row['context_sim']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def write_ocr_correction_outputs(speech_dir: Path, result: dict[str, Any]) -> dict[str, Path]:
    """Write non-destructive OCR-corrected transcript & audit files into speech_dir."""
    speech_dir.mkdir(parents=True, exist_ok=True)
    p_annot = speech_dir / "transcript_ocr_corrected.txt"
    p_clean = speech_dir / "transcript_ocr_corrected_clean.txt"
    p_segs = speech_dir / "segments_ocr_corrected.jsonl"
    p_json = speech_dir / "ocr_corrections.json"
    p_md = speech_dir / "ocr_corrections.md"

    p_annot.write_text(str(result.get("annotated_transcript_text") or "") + "\n", encoding="utf-8")
    p_clean.write_text(str(result.get("corrected_transcript_text") or "") + "\n", encoding="utf-8")
    with p_segs.open("w", encoding="utf-8") as fh:
        for seg in result.get("segments") or []:
            fh.write(json.dumps(seg, ensure_ascii=False) + "\n")
    audit_payload = {
        "window_s": result.get("window_s"),
        "correction_count": result.get("correction_count", 0),
        "corrections": result.get("corrections") or [],
    }
    p_json.write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    p_md.write_text(str(result.get("audit_markdown") or ""), encoding="utf-8")
    return {
        "annotated_transcript": p_annot,
        "clean_transcript": p_clean,
        "corrected_segments": p_segs,
        "audit_json": p_json,
        "audit_markdown": p_md,
    }
