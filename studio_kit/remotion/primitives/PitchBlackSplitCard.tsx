import React from "react";
import { Easing, Img, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { CLAMP, STUDIO_COLORS, STUDIO_FONTS, STUDIO_LAYOUT } from "../DesignTokens";

const resolveMediaSrc = (src: string): string => {
  if (/^(https?:|data:|blob:|\/)/i.test(src)) {
    return src;
  }
  return staticFile(src);
};

export interface SplitCardParagraph {
  /** Optional muted lead-in clause before the emphasized sentence. */
  leadIn?: string;
  /** Main paragraph body text. */
  text: string;
  /** Render as primary blazing-white highlighted statement (default: false; first paragraph defaults true). */
  emphasize?: boolean;
  /** Optional custom text color override. */
  color?: string;
}

export interface PitchBlackSplitCardProps {
  /** Primary condensed gold gradient title lines (left-aligned). */
  titleLines?: string[];
  /** Optional subtle secondary micro caption lines under the title (B7 >= 20px enforced). */
  microSubtitleLines?: string[];
  /** Indented editorial body paragraphs (B7 >= 26px enforced). */
  paragraphs?: SplitCardParagraph[];
  /** Optional bottom heavy-serif muted charcoal display slogan (respects `subtitleSafeBottomPx`). */
  bottomDisplayText?: string;
  /** Optional custom children rendered inside the panel in addition to or instead of structured slots. */
  children?: React.ReactNode;
  /** Which edge of the frame the split panel anchors to (default: "right"). */
  side?: "right" | "left";
  /** Panel width in px at 1080p (default: 874, ~45.5% of 1920). */
  panelWidthPx?: number;
  /** Slide-in start time in seconds (default: 0.16s). */
  startSec?: number;
  /** Slide-in duration in seconds (default: 0.24s). */
  enterDurationSec?: number;
  /** Optional slide-out start time in seconds (omit to stay settled through shot end). */
  exitStartSec?: number;
  /** Slide-out duration in seconds (default: 0.24s). */
  exitDurationSec?: number;
  /** Optional explicit start frame override. */
  startFrame?: number;
  /** Optional explicit enter duration override in frames. */
  enterFrames?: number;
  /** Optional explicit exit start frame override. */
  exitStartFrame?: number;
  /** Optional explicit exit duration override in frames. */
  exitFrames?: number;
  /** Horizontal slide distance in px during entry/exit (default: 340). */
  slideDistancePx?: number;
  /** Peak entry/exit horizontal blur in px (default: 8). */
  enterBlurPx?: number;
  /** Optional subtle dark grayscale scattered backdrop texture image path (`public/` relative or URL). */
  backdropImageSrc?: string;
  /** Opacity for optional dark blurred backdrop texture (default: 0.28). */
  backdropOpacity?: number;
  /** Panel pitch-black base color (default: STUDIO_COLORS.pitchBlack "#050505"). */
  panelBgColor?: string;
  /** Title gradient CSS string (default: champagne-to-warm-amber gold). */
  titleGradient?: string;
  /** Title font size in px (default: 62). */
  titleFontSizePx?: number;
  /** Title horizontal condensed scaleX (default: 0.66). */
  titleScaleX?: number;
  /** Paragraph font size in px (enforced >= STUDIO_LAYOUT.minInfoFontPx = 26, default: 26). */
  paragraphFontSizePx?: number;
  /** Paragraph first-line text indent CSS value (default: "2em"). */
  paragraphIndent?: string;
  /** Bottom display slogan font size in px (default: 112). */
  bottomDisplayFontSizePx?: number;
  /** Desired bottom margin in px for bottom slogan; clamped >= `subtitleSafeBottomPx` (default: 116). */
  bottomMarginPx?: number;
  /** B7/B9 subtitle safe bottom zone clearance in px (default: STUDIO_LAYOUT.subtitleSafeBottomPx = 116). */
  subtitleSafeBottomPx?: number;
  /** Horizontal inner padding in px (default: 56). */
  paddingX?: number;
}

const easeOutCubic = Easing.out(Easing.cubic);
const easeInOutCubic = Easing.inOut(Easing.cubic);

/**
 * Compute normalized split-panel visibility progress `panelT` in `[0, 1]`.
 * Exported so a parent composition can cleanly synchronize `SpeakerStageSlot` pan & brightness compensation.
 */
export function computeSplitPanelProgress(
  frame: number,
  fps: number,
  options: {
    startSec?: number;
    enterDurationSec?: number;
    exitStartSec?: number;
    exitDurationSec?: number;
    startFrame?: number;
    enterFrames?: number;
    exitStartFrame?: number;
    exitFrames?: number;
  } = {},
): number {
  const startF = options.startFrame ?? Math.round((options.startSec ?? 0.16) * fps);
  const enterF = options.enterFrames ?? Math.max(1, Math.round((options.enterDurationSec ?? 0.24) * fps));
  const enterT = interpolate(frame, [startF, startF + enterF], [0, 1], { ...CLAMP, easing: easeOutCubic });

  const resolvedExitStartF =
    options.exitStartFrame ?? (options.exitStartSec !== undefined ? Math.round(options.exitStartSec * fps) : undefined);
  if (resolvedExitStartF === undefined) {
    return enterT;
  }
  const exitF = options.exitFrames ?? Math.max(1, Math.round((options.exitDurationSec ?? 0.24) * fps));
  const exitT = interpolate(frame, [resolvedExitStartF, resolvedExitStartF + exitF], [0, 1], {
    ...CLAMP,
    easing: easeInOutCubic,
  });
  return enterT * (1 - exitT);
}

const STEPPED_PARAGRAPH_COLORS = ["#E0E0E0", "#989898", "#848484", "#747474"] as const;

/**
 * Hard-Edged Pitch-Black Editorial Split Card (H-41 / H-36).
 *
 * Enforces:
 * - Crisp pitch-black `#050505` surface with hard inner boundary shadow (no muddy washed-out gray fill).
 * - B7 readability floor (`>= 26px` body paragraphs, `>= 20px` secondary micro caption).
 * - B9 subtitle safe bottom clearance (`subtitleSafeBottomPx = 116` default) so bottom slogans never collide with subtitles.
 */
export const PitchBlackSplitCard: React.FC<PitchBlackSplitCardProps> = ({
  titleLines = [],
  microSubtitleLines = [],
  paragraphs = [],
  bottomDisplayText,
  children,
  side = "right",
  panelWidthPx = 874,
  startSec = 0.16,
  enterDurationSec = 0.24,
  exitStartSec,
  exitDurationSec = 0.24,
  startFrame,
  enterFrames,
  exitStartFrame,
  exitFrames,
  slideDistancePx = 340,
  enterBlurPx = 8,
  backdropImageSrc,
  backdropOpacity = 0.28,
  panelBgColor = STUDIO_COLORS.pitchBlack,
  titleGradient = "linear-gradient(100deg, #F2DE8A 0%, #E8C36E 55%, #DC9F4D 100%)",
  titleFontSizePx = 62,
  titleScaleX = 0.66,
  paragraphFontSizePx = STUDIO_LAYOUT.minInfoFontPx,
  paragraphIndent = "2em",
  bottomDisplayFontSizePx = 112,
  bottomMarginPx = STUDIO_LAYOUT.subtitleSafeBottomPx,
  subtitleSafeBottomPx = STUDIO_LAYOUT.subtitleSafeBottomPx,
  paddingX = 56,
}) => {
  const frame = useCurrentFrame();
  const { fps, height } = useVideoConfig();

  const panelT = computeSplitPanelProgress(frame, fps, {
    startSec,
    enterDurationSec,
    exitStartSec,
    exitDurationSec,
    startFrame,
    enterFrames,
    exitStartFrame,
    exitFrames,
  });

  if (panelT <= 0.01) {
    return null;
  }

  const sign = side === "right" ? 1 : -1;
  const panelX = interpolate(panelT, [0, 1], [slideDistancePx * sign, 0], CLAMP);
  const panelBlur = interpolate(panelT, [0, 0.75, 1], [Math.max(0, enterBlurPx), enterBlurPx * 0.18, 0], CLAMP);

  const safeBottomPx = Math.max(subtitleSafeBottomPx, bottomMarginPx);
  const safeParaFontPx = Math.max(STUDIO_LAYOUT.minInfoFontPx, paragraphFontSizePx);
  const safeMicroFontPx = STUDIO_LAYOUT.minSecondaryFontPx;
  const innerWidth = Math.max(200, panelWidthPx - paddingX * 2);
  const resolvedBackdrop = backdropImageSrc ? resolveMediaSrc(backdropImageSrc) : undefined;

  return (
    <div
      style={{
        position: "absolute",
        top: 0,
        ...(side === "right" ? { right: 0 } : { left: 0 }),
        width: panelWidthPx,
        height,
        backgroundColor: panelBgColor,
        opacity: panelT,
        transform: `translate3d(${panelX.toFixed(2)}px, 0, 0)`,
        filter: panelBlur > 0.2 ? `blur(${panelBlur.toFixed(2)}px)` : undefined,
        overflow: "hidden",
        boxShadow: side === "right" ? "-12px 0 36px rgba(0,0,0,0.72)" : "12px 0 36px rgba(0,0,0,0.72)",
      }}
    >
      {/* Optional multi-angle dark blurred backdrop texture kept deeply subdued */}
      {resolvedBackdrop && backdropOpacity > 0 && (
        <div
          style={{
            position: "absolute",
            inset: -40,
            pointerEvents: "none",
            opacity: Math.min(0.45, Math.max(0, backdropOpacity)),
            filter: "grayscale(100%) brightness(0.38) contrast(1.36) blur(5px)",
          }}
        >
          <Img
            src={resolvedBackdrop}
            style={{ position: "absolute", left: -40, top: 40, width: 760, transform: "rotate(-28deg)" }}
          />
          <Img
            src={resolvedBackdrop}
            style={{ position: "absolute", left: 260, top: 220, width: 780, transform: "rotate(24deg)" }}
          />
          <Img
            src={resolvedBackdrop}
            style={{ position: "absolute", left: -80, top: 520, width: 800, transform: "rotate(-14deg)" }}
          />
          <Img
            src={resolvedBackdrop}
            style={{ position: "absolute", left: 210, top: 710, width: 760, transform: "rotate(18deg)" }}
          />
        </div>
      )}

      {/* Perimeter pitch-black vignette keeping edges strictly black */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          background:
            "radial-gradient(ellipse 72% 64% at 56% 52%, rgba(5,5,5,0.06) 0%, rgba(4,4,4,0.46) 68%, rgba(3,3,3,0.92) 100%)",
          pointerEvents: "none",
        }}
      />

      {/* Structured editorial content stack with bottom safe-zone protection */}
      <div
        style={{
          position: "relative",
          width: "100%",
          height: "100%",
          padding: `84px ${paddingX}px ${safeBottomPx + (bottomDisplayText ? 124 : 24)}px ${paddingX}px`,
          boxSizing: "border-box",
          display: "flex",
          flexDirection: "column",
        }}
      >
        {titleLines.length > 0 && (
          <div
            style={{
              width: Math.round(innerWidth / Math.max(0.4, titleScaleX)),
              transform: `scaleX(${titleScaleX})`,
              transformOrigin: "left top",
              fontFamily: STUDIO_FONTS.condensed,
              fontWeight: 400,
              fontSize: Math.max(STUDIO_LAYOUT.minInfoFontPx, titleFontSizePx),
              lineHeight: 1.4,
              letterSpacing: "0.01em",
              background: titleGradient,
              WebkitBackgroundClip: "text",
              WebkitTextFillColor: "transparent",
            }}
          >
            {titleLines.map((line, i) => (
              <div key={i}>{line}</div>
            ))}
          </div>
        )}

        {microSubtitleLines.length > 0 && (
          <div
            style={{
              marginTop: 14,
              transform: "scaleX(0.90)",
              transformOrigin: "left top",
              fontFamily: STUDIO_FONTS.sans,
              fontSize: safeMicroFontPx,
              fontWeight: 500,
              lineHeight: 1.38,
              color: "#525252",
            }}
          >
            {microSubtitleLines.map((line, i) => (
              <div key={i}>{line}</div>
            ))}
          </div>
        )}

        {paragraphs.length > 0 && (
          <div
            style={{
              marginTop: 28,
              width: Math.round(innerWidth / 0.94),
              transform: "scaleX(0.94)",
              transformOrigin: "left top",
              fontFamily: STUDIO_FONTS.sans,
              fontSize: safeParaFontPx,
              lineHeight: 1.66,
              letterSpacing: "0.01em",
            }}
          >
            {paragraphs.map((p, idx) => {
              const isPrimary = p.emphasize ?? idx === 0;
              const fallbackColor = STEPPED_PARAGRAPH_COLORS[Math.min(idx, STEPPED_PARAGRAPH_COLORS.length - 1)];
              return (
                <p
                  key={idx}
                  style={{
                    margin: idx < paragraphs.length - 1 ? "0 0 14px 0" : 0,
                    textIndent: paragraphIndent,
                    fontWeight: isPrimary ? 900 : 400,
                    color: p.color ?? (isPrimary ? "#FFFFFF" : fallbackColor),
                  }}
                >
                  {p.leadIn && <span style={{ color: "#9A9A9A" }}>{p.leadIn}</span>}
                  <span style={isPrimary ? { color: p.color ?? "#FFFFFF", textShadow: "0 0 8px rgba(255,255,255,0.32)" } : undefined}>
                    {p.text}
                  </span>
                </p>
              );
            })}
          </div>
        )}

        {children}
      </div>

      {/* Bottom heavy-serif muted charcoal display slogan (clamped safely above subtitles!) */}
      {bottomDisplayText && (
        <div
          style={{
            position: "absolute",
            left: paddingX,
            bottom: safeBottomPx,
            fontFamily: STUDIO_FONTS.displaySerif,
            fontWeight: 900,
            fontSize: Math.max(STUDIO_LAYOUT.minInfoFontPx, bottomDisplayFontSizePx),
            lineHeight: 1.0,
            letterSpacing: "-0.02em",
            whiteSpace: "nowrap",
            transform: "scaleX(0.62)",
            transformOrigin: "left bottom",
            background: "linear-gradient(180deg, #6B6A66 0%, #5C5B57 55%, #4E4D49 100%)",
            WebkitBackgroundClip: "text",
            WebkitTextFillColor: "transparent",
            opacity: 0.9,
            pointerEvents: "none",
          }}
        >
          {bottomDisplayText}
        </div>
      )}
    </div>
  );
};
