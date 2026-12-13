import React from "react";
import { Easing, interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { CLAMP, STUDIO_COLORS, STUDIO_LAYOUT } from "../DesignTokens";

export interface DualClipHighlightTextProps {
  /** Phrase text to reveal with synchronized inverted highlight bar. */
  text: string;
  /** Sweep start time in seconds (default: 0). */
  startSec?: number;
  /** Sweep duration in seconds (default: 0.40s). */
  durationSec?: number;
  /** Optional explicit start frame override. */
  startFrame?: number;
  /** Optional explicit duration override in frames. */
  durationFrames?: number;
  /** Optional direct normalized sweep progress override (0..1). */
  progress?: number;
  /** Sweep direction (default: "ltr"). */
  direction?: "ltr" | "rtl";
  /** Text color before the highlighter bar crosses it (default: "#F4F2EE"). */
  baseColor?: string;
  /** Highlighter sweep fill color (default: STUDIO_COLORS.terracotta). */
  highlightBgColor?: string;
  /** Inverted text color inside the swept highlight bar (default: "#14110F"). */
  highlightTextColor?: string;
  /** Padding around the highlighted span (default: "2px 8px"). */
  padding?: string;
  /** Optional corner radius in px (default: 0). */
  borderRadiusPx?: number;
  /** Optional font family override (inherits parent typography when omitted). */
  fontFamily?: string;
  /** Optional font size in px (enforced >= minInfoFontPx when specified). */
  fontSizePx?: number;
  /** Optional font weight override. */
  fontWeight?: number;
  /** Easing function for the sweep progress (default: easeOutCubic). */
  easing?: (t: number) => number;
  /** Additional inline styles mirrored across both base and inverted text layers. */
  style?: React.CSSProperties;
}

const defaultEasing = Easing.out(Easing.cubic);

/**
 * Dual-Layer Clip-Path Inverted Highlight Sweep (H-34).
 *
 * Superimposes an inverted-color copy directly over the base text and reveals it via CSS `clipPath: inset(...)`,
 * ensuring exact pixel-edge text inversion with zero layout reflow or sub-pixel glyph jitter.
 */
export const DualClipHighlightText: React.FC<DualClipHighlightTextProps> = ({
  text,
  startSec = 0,
  durationSec = 0.4,
  startFrame,
  durationFrames,
  progress,
  direction = "ltr",
  baseColor = "#F4F2EE",
  highlightBgColor = STUDIO_COLORS.terracotta,
  highlightTextColor = "#14110F",
  padding = "2px 8px",
  borderRadiusPx = 0,
  fontFamily,
  fontSizePx,
  fontWeight,
  easing = defaultEasing,
  style,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const resolvedStartF = startFrame ?? Math.round(startSec * fps);
  const resolvedDurF = durationFrames ?? Math.max(1, Math.round(durationSec * fps));

  const pct =
    progress !== undefined
      ? Math.max(0, Math.min(1, progress)) * 100
      : interpolate(frame, [resolvedStartF, resolvedStartF + resolvedDurF], [0, 100], {
          ...CLAMP,
          easing,
        });

  const sharedTypography: React.CSSProperties = {
    display: "inline-block",
    padding,
    borderRadius: borderRadiusPx,
    whiteSpace: "nowrap",
    ...(fontFamily ? { fontFamily } : undefined),
    ...(fontSizePx !== undefined ? { fontSize: Math.max(STUDIO_LAYOUT.minInfoFontPx, fontSizePx) } : undefined),
    ...(fontWeight !== undefined ? { fontWeight } : undefined),
    ...style,
  };

  const clipPath =
    direction === "rtl"
      ? `inset(0 0 0 ${(100 - pct).toFixed(2)}%)`
      : `inset(0 ${(100 - pct).toFixed(2)}% 0 0)`;

  return (
    <span style={{ position: "relative", display: "inline-block", ...(fontFamily ? { fontFamily } : undefined) }}>
      <span
        style={{
          ...sharedTypography,
          color: baseColor,
          backgroundColor: "transparent",
        }}
      >
        {text}
      </span>
      <span
        aria-hidden="true"
        style={{
          ...sharedTypography,
          position: "absolute",
          inset: 0,
          color: highlightTextColor,
          backgroundColor: highlightBgColor,
          clipPath,
          WebkitClipPath: clipPath,
          pointerEvents: "none",
        }}
      >
        {text}
      </span>
    </span>
  );
};
