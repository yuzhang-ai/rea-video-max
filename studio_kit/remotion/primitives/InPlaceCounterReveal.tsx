import React, { useId } from "react";
import { AbsoluteFill, Easing, Img, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { CLAMP, STUDIO_COLORS, STUDIO_FONTS, STUDIO_LAYOUT } from "../DesignTokens";

const resolveMediaSrc = (src: string): string => {
  if (/^(https?:|data:|blob:|\/)/i.test(src)) {
    return src;
  }
  return staticFile(src);
};

export interface InPlaceCounterRevealProps {
  /** Starting numeric value (default: 0). */
  fromValue?: number;
  /** Target settled numeric value. */
  toValue: number;
  /** Step increment between discrete crossfaded states (default: 1). */
  stepSize?: number;
  /** Optional prefix rendered immediately before the counter slot (e.g. "+", "$"). */
  prefixLabel?: string;
  /** Optional unit label rendered next to the counter (e.g. "B params", "%"). */
  unitLabel?: string;
  /** Custom formatter for each integer/stepped counter value (default: rounded integer string). */
  formatValue?: (val: number) => string;
  /** Start time of the count & opacity ramp in seconds (default: 0.24s). */
  startSec?: number;
  /** Duration of the numeric count transition in seconds (default: 0.48s). */
  countDurationSec?: number;
  /** Duration of the synchronized master opacity fade in seconds (default: 0.52s). */
  fadeDurationSec?: number;
  /** Duration of initial optical defocus blur settle in seconds (default: 0.24s). */
  blurDurationSec?: number;
  /** Optional explicit start frame override. */
  startFrame?: number;
  /** Optional explicit count duration override in frames. */
  countDurationFrames?: number;
  /** Initial blur radius in px at start of reveal (default: 2.2). */
  initialBlurPx?: number;
  /** Primary ink color for counter digits & labels (default: "#331906"). */
  inkColor?: string;
  /** Blend mode for tactile paper-ink integration (default: "multiply"; use "normal" on dark backdrops). */
  mixBlendMode?: React.CSSProperties["mixBlendMode"];
  /** Font family for the primary numeric digit slot (default: STUDIO_FONTS.condensed). */
  digitFontFamily?: string;
  /** Font size in px for the primary counter digits (default: 420). */
  digitFontSizePx?: number;
  /** Horizontal condensed scaleX applied to digits (default: 0.56). */
  digitScaleX?: number;
  /** Explicit width in px for the superimposed digit slot (auto-estimated when omitted). */
  digitSlotWidthPx?: number;
  /** Explicit height in px for the superimposed digit slot (defaults to ~0.92 * digitFontSizePx). */
  digitSlotHeightPx?: number;
  /** Font family for `unitLabel` / `prefixLabel` (default: STUDIO_FONTS.bodyLight). */
  unitFontFamily?: string;
  /** Font size in px for `unitLabel` / `prefixLabel` (default: 96, clamped >= minInfoFontPx). */
  unitFontSizePx?: number;
  /** Horizontal scaleX for `unitLabel` (default: 0.88). */
  unitScaleX?: number;
  /** Optional subtle zoom scale multiplier applied cleanly from left-center (clamped >= 1.0 when set). */
  scale?: number;
  /** Easing curve across the numeric transition (default: gentle easeOutQuad). */
  easing?: (t: number) => number;
  /** Optional container inline styles (e.g. absolute positioning). */
  style?: React.CSSProperties;
}

const defaultCountEasing = Easing.out(Easing.quad);

/**
 * In-Place Crossfading Numeric Counter Reveal (H-40).
 *
 * Crossfades consecutive numeric states directly in place (zero slot-machine scroll, zero layout jump)
 * with synchronized master opacity ramp, subtle defocus settle, and optional multiply ink blending.
 */
export const InPlaceCounterReveal: React.FC<InPlaceCounterRevealProps> = ({
  fromValue = 0,
  toValue,
  stepSize = 1,
  prefixLabel,
  unitLabel,
  formatValue = (v) => String(Math.round(v)),
  startSec = 0.24,
  countDurationSec = 0.48,
  fadeDurationSec = 0.52,
  blurDurationSec = 0.24,
  startFrame,
  countDurationFrames,
  initialBlurPx = 2.2,
  inkColor = "#331906",
  mixBlendMode = "multiply",
  digitFontFamily = STUDIO_FONTS.condensed,
  digitFontSizePx = 420,
  digitScaleX = 0.56,
  digitSlotWidthPx,
  digitSlotHeightPx,
  unitFontFamily = STUDIO_FONTS.bodyLight,
  unitFontSizePx = 96,
  unitScaleX = 0.88,
  scale,
  easing = defaultCountEasing,
  style,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const resolvedStartF = startFrame ?? Math.round(startSec * fps);
  const resolvedCountF = countDurationFrames ?? Math.max(1, Math.round(countDurationSec * fps));
  const resolvedFadeF = Math.max(1, Math.round(fadeDurationSec * fps));
  const resolvedBlurF = Math.max(1, Math.round(blurDurationSec * fps));

  const masterOp = interpolate(frame, [resolvedStartF - 1, resolvedStartF, resolvedStartF + resolvedFadeF], [0, 0.08, 1], CLAMP);
  if (masterOp <= 0.004) {
    return null;
  }

  const progress = interpolate(frame, [resolvedStartF, resolvedStartF + resolvedCountF], [0, 1], {
    ...CLAMP,
    easing,
  });

  const safeStep = Math.max(1e-4, Math.abs(stepSize));
  const rawVal = fromValue + (toValue - fromValue) * progress;
  const goingUp = toValue >= fromValue;
  const stepsFromStart = Math.abs(rawVal - fromValue) / safeStep;
  const lowerStepIdx = Math.floor(stepsFromStart);
  const upperStepIdx = Math.ceil(stepsFromStart);
  const blendFrac = stepsFromStart - lowerStepIdx;

  const clampTarget = (v: number) =>
    goingUp ? Math.min(toValue, Math.max(fromValue, v)) : Math.max(toValue, Math.min(fromValue, v));

  const lowerVal = clampTarget(fromValue + (goingUp ? 1 : -1) * lowerStepIdx * safeStep);
  const upperVal = clampTarget(fromValue + (goingUp ? 1 : -1) * upperStepIdx * safeStep);

  const lowerText = formatValue(lowerVal);
  const upperText = formatValue(upperVal);
  const maxChars = Math.max(formatValue(fromValue).length, formatValue(toValue).length, 1);

  const digitBlur = interpolate(frame, [resolvedStartF, resolvedStartF + resolvedBlurF], [Math.max(0, initialBlurPx), 0], CLAMP);
  const safeDigitSize = Math.max(STUDIO_LAYOUT.minInfoFontPx, digitFontSizePx);
  const safeUnitSize = Math.max(STUDIO_LAYOUT.minInfoFontPx, unitFontSizePx);

  const slotW = digitSlotWidthPx ?? Math.round(maxChars * safeDigitSize * 0.62 * digitScaleX + 24);
  const slotH = digitSlotHeightPx ?? Math.round(safeDigitSize * 0.92);

  const singleDigitStyle: React.CSSProperties = {
    position: "absolute",
    left: 0,
    bottom: 0,
    fontFamily: digitFontFamily,
    fontWeight: 700,
    fontSize: safeDigitSize,
    lineHeight: 0.88,
    color: inkColor,
    transform: `scaleX(${digitScaleX})`,
    transformOrigin: "left bottom",
    fontVariantNumeric: "tabular-nums",
    whiteSpace: "nowrap",
    userSelect: "none",
  };

  const labelStyle: React.CSSProperties = {
    display: "inline-block",
    fontFamily: unitFontFamily,
    fontWeight: 300,
    fontSize: safeUnitSize,
    lineHeight: 1.0,
    color: inkColor,
    transform: `scaleX(${unitScaleX})`,
    transformOrigin: "left bottom",
    marginBottom: Math.round(safeUnitSize * 0.18),
    whiteSpace: "nowrap",
  };

  return (
    <div
      style={{
        display: "inline-flex",
        alignItems: "flex-end",
        opacity: masterOp,
        mixBlendMode,
        filter: digitBlur > 0.1 ? `blur(${digitBlur.toFixed(2)}px)` : undefined,
        ...(scale !== undefined ? { transform: `scale(${Math.max(1.0, scale).toFixed(4)})`, transformOrigin: "left center" } : undefined),
        ...style,
      }}
    >
      {prefixLabel && <span style={{ ...labelStyle, marginRight: 6 }}>{prefixLabel}</span>}

      <div style={{ position: "relative", width: slotW, height: slotH, display: "inline-block", flexShrink: 0 }}>
        <span style={{ ...singleDigitStyle, opacity: 1 - blendFrac }}>{lowerText}</span>
        {blendFrac > 0.01 && lowerText !== upperText && (
          <span style={{ ...singleDigitStyle, opacity: blendFrac }}>{upperText}</span>
        )}
      </div>

      {unitLabel && <span style={{ ...labelStyle, marginLeft: -6 }}>{unitLabel}</span>}
    </div>
  );
};

export interface MatteLaidPaperBackdropProps {
  /** Optional static archival paper texture path (relative to `public/` or URL). */
  paperTextureSrc?: string;
  /** Subtle camera settle scale (clamped >= 1.0, default: 1.0). */
  scale?: number;
  /** Base paper fill color (default: "#CFCBC4"). */
  baseColor?: string;
  /** Static horizontal fiber weave opacity (0..1, default: 0.28). */
  fiberOpacity?: number;
  /** Soft perimeter studio vignette opacity (0..1, default: 0.28). */
  vignetteOpacity?: number;
  /** Optional foreground content layered over the paper surface. */
  children?: React.ReactNode;
}

/**
 * Optional static matte laid/linen paper backdrop companion for `InPlaceCounterReveal`.
 * Enforces R5 (`scale >= 1.0`) and R6 (fixed-seed static SVG horizontal weave, zero per-frame animation).
 */
export const MatteLaidPaperBackdrop: React.FC<MatteLaidPaperBackdropProps> = ({
  paperTextureSrc,
  scale = 1.0,
  baseColor = STUDIO_COLORS.coldPaperBg,
  fiberOpacity = 0.28,
  vignetteOpacity = 0.28,
  children,
}) => {
  const rawId = useId();
  const filterId = `laid-paper-${rawId.replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const safeScale = Math.max(1.0, scale);
  const resolvedTex = paperTextureSrc ? resolveMediaSrc(paperTextureSrc) : undefined;

  return (
    <AbsoluteFill style={{ backgroundColor: baseColor, overflow: "hidden" }}>
      <div
        style={{
          position: "absolute",
          inset: "-6%",
          width: "112%",
          height: "112%",
          transform: `scale(${safeScale.toFixed(4)})`,
          background:
            "radial-gradient(ellipse 74% 68% at 64% 44%, #DEDCD6 0%, #CFCBC4 48%, #A6A29A 84%, #827E76 100%)",
        }}
      >
        {resolvedTex && (
          <Img
            src={resolvedTex}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              objectFit: "cover",
              opacity: 0.36,
              filter: "brightness(1.06) contrast(0.96) sepia(0.08) blur(2.4px)",
              mixBlendMode: "multiply",
            }}
          />
        )}

        {fiberOpacity > 0 && (
          <svg
            width="100%"
            height="100%"
            style={{ position: "absolute", inset: 0, opacity: fiberOpacity, filter: "blur(1.2px)", mixBlendMode: "multiply" }}
          >
            <defs>
              <filter id={filterId}>
                <feTurbulence type="fractalNoise" baseFrequency="0.014 0.26" numOctaves={3} seed={11} />
                <feColorMatrix type="saturate" values="0" />
              </filter>
            </defs>
            <rect width="100%" height="100%" filter={`url(#${filterId})`} />
          </svg>
        )}
      </div>

      {children}

      {vignetteOpacity > 0 && (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            background: `radial-gradient(ellipse 78% 76% at 54% 48%, rgba(0,0,0,0) 52%, rgba(0,0,0,${(vignetteOpacity * 0.5).toFixed(3)}) 84%, rgba(0,0,0,${vignetteOpacity.toFixed(3)}) 100%)`,
          }}
        />
      )}
    </AbsoluteFill>
  );
};
