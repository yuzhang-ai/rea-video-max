import React from "react";
import { Easing, interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { CLAMP, STUDIO_COLORS, STUDIO_FONTS, STUDIO_LAYOUT } from "../DesignTokens";

export interface CharRiseItem {
  /** Single glyph or cluster to animate independently. */
  ch: string;
  /** Optional accent highlight flag (uses `accentColor`). */
  accent?: boolean;
  /** Optional custom vertical rise distance override in px. */
  risePx?: number;
  /** Optional custom per-character rise duration override in seconds. */
  durationSec?: number;
  /** Optional explicit start frame override for this single glyph. */
  startFrame?: number;
}

export interface CharVerticalRiseLineProps {
  /** Text string to split into grapheme/character units (ignored when `chars` is explicitly supplied). */
  text?: string;
  /** Optional explicit per-character descriptors (takes precedence over `text`). */
  chars?: CharRiseItem[];
  /** Substrings within `text` that should render in `accentColor`. */
  accentWords?: string[];
  /** Explicit 0-based character indices to render in `accentColor`. */
  accentIndices?: number[];
  /** Start time of the first character in seconds (default: 0). */
  startSec?: number;
  /** Optional explicit start frame override. */
  startFrame?: number;
  /** Delay between consecutive characters in seconds (default: 0.14s). */
  staggerSec?: number;
  /** Per-character rise duration in seconds (default: 0.22s). */
  charDurationSec?: number;
  /**
   * Optional total shot duration in seconds (BC-71 / R5 Tail Completion Clamp).
   * When set, automatically compresses stagger (and duration if needed) so the final character
   * reaches `opacity >= 0.80` at least 3 frames before the end of the shot.
   */
  shotDurationSec?: number;
  /** Optional explicit shot duration override in frames for BC-71 tail completion clamp. */
  shotDurationFrames?: number;
  /** Short bottom-to-top rise travel in px (default: 46). */
  risePx?: number;
  /** Initial optical defocus blur in px at char entry (default: 2.8). */
  initialBlurPx?: number;
  /** Horizontal alignment (default: "left"). */
  align?: "left" | "center" | "right";
  /** Primary glyph color (default: "#F8F8F8"). */
  color?: string;
  /** Accent glyph color (default: STUDIO_COLORS.vermilion "#DE481C"). */
  accentColor?: string;
  /** Font family (default: STUDIO_FONTS.displaySerif). */
  fontFamily?: string;
  /** Font size in px (enforced >= STUDIO_LAYOUT.minInfoFontPx = 26, default: 104). */
  fontSizePx?: number;
  /** Font weight (default: 900). */
  fontWeight?: number;
  /** Condensed horizontal scaleX (default: 0.78). */
  scaleX?: number;
  /** Line height ratio (default: 1.24). */
  lineHeight?: number;
  /** Optional text shadow CSS value (default: crisp dark drop shadow). */
  textShadow?: string;
  /** Optional bottom position in px; automatically clamped >= `subtitleSafeBottomPx` when specified. */
  bottomPx?: number;
  /** B7/B9 subtitle safe bottom clearance in px (default: STUDIO_LAYOUT.subtitleSafeBottomPx = 116). */
  subtitleSafeBottomPx?: number;
  /** Optional extra container style overrides. */
  style?: React.CSSProperties;
}

export interface ComputedCharTiming {
  startF: number;
  durF: number;
}

const easeOutCubic = Easing.out(Easing.cubic);
const OPACITY_REACH_RATIO = 0.85;
const TARGET_TAIL_OPACITY = 0.8;

/**
 * Pure BC-71 / R5 Tail Completion Clamp scheduler.
 *
 * Ensures that when `shotDurationFrames` is provided, the final character reaches `opacity >= 0.80`
 * by frame `shotDurationFrames - 4` (at least 3 frames before final rendered frame `shotDurationFrames - 1`).
 */
export function computeClampedCharSchedule(
  charCount: number,
  startF: number,
  rawStaggerF: number,
  rawCharDurF: number,
  shotDurationFrames?: number,
): ComputedCharTiming[] {
  if (charCount <= 0) {
    return [];
  }

  let effectiveDurF = Math.max(1, rawCharDurF);
  let effectiveStaggerF = Math.max(0, rawStaggerF);

  if (shotDurationFrames !== undefined && shotDurationFrames > 0) {
    // Final rendered frame is (shotDurationFrames - 1); >= 3 frames before shot end -> deadline = shotDurationFrames - 4
    const deadlineF = Math.max(0, shotDurationFrames - 4);
    const opacity80Offset = effectiveDurF * OPACITY_REACH_RATIO * TARGET_TAIL_OPACITY;

    if (startF + opacity80Offset > deadlineF) {
      const remaining = Math.max(0.5, deadlineF - startF);
      effectiveDurF = Math.max(1, remaining / (OPACITY_REACH_RATIO * TARGET_TAIL_OPACITY));
    }

    if (charCount > 1) {
      const updatedOffset = effectiveDurF * OPACITY_REACH_RATIO * TARGET_TAIL_OPACITY;
      const maxLastStartF = Math.max(startF, deadlineF - updatedOffset);
      const maxStagger = Math.max(0, (maxLastStartF - startF) / (charCount - 1));
      effectiveStaggerF = Math.min(effectiveStaggerF, maxStagger);
    }
  }

  return Array.from({ length: charCount }, (_, i) => ({
    startF: startF + i * effectiveStaggerF,
    durF: effectiveDurF,
  }));
}

const buildAccentIndexSet = (text: string, accentWords: string[], accentIndices: number[]): Set<number> => {
  const accented = new Set<number>(accentIndices);
  for (const word of accentWords) {
    if (!word) continue;
    let searchFrom = 0;
    while (searchFrom < text.length) {
      const hit = text.indexOf(word, searchFrom);
      if (hit === -1) break;
      const prefixLen = Array.from(text.slice(0, hit)).length;
      const wordLen = Array.from(word).length;
      for (let i = 0; i < wordLen; i++) {
        accented.add(prefixLen + i);
      }
      searchFrom = hit + word.length;
    }
  }
  return accented;
};

/**
 * Per-Character Short Vertical Rise Kinetic Line (H-43 / H-30).
 *
 * Animates each character strictly bottom-to-top (`+46px -> 0px`) with subtle defocus blur (`2.8 -> 0px`),
 * constant `scale = 1.0`, zero horizontal drift, and built-in BC-71 tail completion clamping.
 */
export const CharVerticalRiseLine: React.FC<CharVerticalRiseLineProps> = ({
  text = "",
  chars,
  accentWords = [],
  accentIndices = [],
  startSec = 0,
  startFrame,
  staggerSec = 0.14,
  charDurationSec = 0.22,
  shotDurationSec,
  shotDurationFrames,
  risePx = 46,
  initialBlurPx = 2.8,
  align = "left",
  color = "#F8F8F8",
  accentColor = STUDIO_COLORS.vermilion,
  fontFamily = STUDIO_FONTS.displaySerif,
  fontSizePx = 104,
  fontWeight = 900,
  scaleX = 0.78,
  lineHeight = 1.24,
  textShadow = "0 6px 20px rgba(0,0,0,0.78)",
  bottomPx,
  subtitleSafeBottomPx = STUDIO_LAYOUT.subtitleSafeBottomPx,
  style,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const resolvedItems: CharRiseItem[] = React.useMemo(() => {
    if (chars && chars.length > 0) {
      return chars;
    }
    const accentSet = buildAccentIndexSet(text, accentWords, accentIndices);
    return Array.from(text).map((ch, idx) => ({
      ch,
      accent: accentSet.has(idx),
    }));
  }, [chars, text, accentWords, accentIndices]);

  const resolvedStartF = startFrame ?? startSec * fps;
  const rawStaggerF = staggerSec * fps;
  const rawCharDurF = Math.max(1, charDurationSec * fps);
  const totalShotF =
    shotDurationFrames ?? (shotDurationSec !== undefined ? Math.max(1, Math.round(shotDurationSec * fps)) : undefined);

  const schedule = computeClampedCharSchedule(
    resolvedItems.length,
    resolvedStartF,
    rawStaggerF,
    rawCharDurF,
    totalShotF,
  );

  const justifyContent =
    align === "right" ? "flex-end" : align === "center" ? "center" : "flex-start";
  const transformOrigin =
    align === "right" ? "right center" : align === "center" ? "center center" : "left center";

  const safeBottomStyle: React.CSSProperties =
    bottomPx !== undefined
      ? { position: "absolute", bottom: Math.max(subtitleSafeBottomPx, bottomPx) }
      : {};

  return (
    <div
      style={{
        display: "flex",
        justifyContent,
        fontFamily,
        fontWeight,
        fontSize: Math.max(STUDIO_LAYOUT.minInfoFontPx, fontSizePx),
        lineHeight,
        transform: `scaleX(${scaleX})`,
        transformOrigin,
        whiteSpace: "nowrap",
        textShadow,
        ...safeBottomStyle,
        ...style,
      }}
    >
      {resolvedItems.map((item, i) => {
        const slot = schedule[i];
        const charStartF = item.startFrame ?? slot.startF;
        const charDurF = item.durationSec !== undefined ? Math.max(1, item.durationSec * fps) : slot.durF;
        const dy = item.risePx ?? risePx;

        const p = interpolate(frame, [charStartF, charStartF + charDurF], [0, 1], {
          ...CLAMP,
          easing: easeOutCubic,
        });
        const op = interpolate(frame, [charStartF, charStartF + charDurF * OPACITY_REACH_RATIO], [0, 1], CLAMP);
        const blur = (1 - p) * Math.max(0, initialBlurPx);
        const translateY = (1 - p) * dy;

        return (
          <span
            key={i}
            style={{
              display: "inline-block",
              color: item.accent ? accentColor : color,
              opacity: op,
              transform: `translate3d(0, ${translateY.toFixed(2)}px, 0)`,
              filter: blur > 0.1 ? `blur(${blur.toFixed(2)}px)` : undefined,
              whiteSpace: "pre",
            }}
          >
            {item.ch}
          </span>
        );
      })}
    </div>
  );
};
