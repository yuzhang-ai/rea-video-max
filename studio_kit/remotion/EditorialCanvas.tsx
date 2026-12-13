import React from "react";
import {
  AbsoluteFill,
  Easing,
  Img,
  OffthreadVideo,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { CLAMP, STUDIO_COLORS, STUDIO_FONTS, STUDIO_LAYOUT } from "./DesignTokens";

/**
 * Clean static warm-paper / grid background (zero animated noise BC-58, zero 900f continuous zoom creep H-16).
 */
export const LightEditorialBg: React.FC<{
  variant?: "paper" | "grid" | "blueprint" | "alert";
  paperTextureSrc?: string;
  bgColor?: string;
}> = ({ variant = "grid", paperTextureSrc, bgColor = STUDIO_COLORS.paperBg }) => {
  const gridLineColor =
    variant === "blueprint"
      ? "rgba(45, 100, 246, 0.075)"
      : variant === "alert"
        ? "rgba(217, 56, 58, 0.065)"
        : "rgba(35, 30, 22, 0.055)";

  const accentWash =
    variant === "blueprint"
      ? "radial-gradient(ellipse 68% 60% at 50% 42%, rgba(45, 100, 246, 0.07) 0%, transparent 70%)"
      : variant === "alert"
        ? "radial-gradient(ellipse 64% 58% at 50% 44%, rgba(217, 56, 58, 0.075) 0%, transparent 70%)"
        : "radial-gradient(ellipse 66% 58% at 50% 44%, rgba(255, 252, 242, 0.55) 0%, transparent 72%)";

  return (
    <AbsoluteFill style={{ background: bgColor, overflow: "hidden" }}>
      {paperTextureSrc && (
        <Img
          src={staticFile(paperTextureSrc)}
          style={{
            width: "100%",
            height: "100%",
            objectFit: "cover",
            opacity: variant === "paper" ? 0.96 : 0.72,
          }}
        />
      )}
      <AbsoluteFill
        style={{
          background:
            variant === "paper" ? "rgba(248, 243, 234, 0.22)" : "rgba(248, 244, 236, 0.42)",
        }}
      />
      {variant !== "paper" && (
        <AbsoluteFill
          style={{
            backgroundImage: `linear-gradient(to right, ${gridLineColor} 1px, transparent 1px), linear-gradient(to bottom, ${gridLineColor} 1px, transparent 1px)`,
            backgroundSize: "48px 48px",
          }}
        />
      )}
      <AbsoluteFill style={{ background: accentWash }} />
    </AbsoluteFill>
  );
};

/**
 * Optional top context header (use sparingly — never repeat as a default PPT header shell, BC-22).
 * Secondary eyebrow enforces B7 >= 20px readability floor.
 */
export const EditorialHeader: React.FC<{
  eyebrow?: string;
  title: string;
  accent?: string;
}> = ({ eyebrow, title, accent = STUDIO_COLORS.amber }) => (
  <div
    style={{
      position: "absolute",
      left: STUDIO_LAYOUT.marginX,
      right: STUDIO_LAYOUT.marginX,
      top: STUDIO_LAYOUT.headerTop,
      zIndex: 20,
    }}
  >
    {eyebrow && (
      <div
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: 8,
          padding: "4px 12px",
          borderRadius: 4,
          background: `${accent}18`,
          border: `1px solid ${accent}44`,
          fontFamily: STUDIO_FONTS.sans,
          fontSize: STUDIO_LAYOUT.minSecondaryFontPx,
          fontWeight: 700,
          letterSpacing: 1.4,
          color: accent,
        }}
      >
        <span
          style={{
            width: 7,
            height: 7,
            borderRadius: 99,
            background: accent,
            display: "inline-block",
          }}
        />
        {eyebrow}
      </div>
    )}
    <div
      style={{
        marginTop: eyebrow ? 10 : 0,
        fontFamily: STUDIO_FONTS.serif,
        fontWeight: 900,
        fontSize: 44,
        lineHeight: 1.15,
        letterSpacing: 1.5,
        color: STUDIO_COLORS.ink,
      }}
    >
      {title}
    </div>
  </div>
);

/**
 * Subtle restrained vignette (zero flicker, preserves paper luminance).
 */
export const MasterGradingPass: React.FC = () => (
  <AbsoluteFill
    style={{
      pointerEvents: "none",
      background:
        "radial-gradient(ellipse 84% 80% at 50% 48%, transparent 66%, rgba(20,16,10,0.16) 100%)",
    }}
  />
);

/**
 * Bottom high-contrast single-line subtitle pill (<=16 visual chars, respects 116px safe bottom band).
 */
export const SubtitlePill: React.FC<{ text: string }> = ({ text }) => (
  <AbsoluteFill style={{ justifyContent: "flex-end", alignItems: "center", pointerEvents: "none" }}>
    <div
      style={{
        marginBottom: STUDIO_LAYOUT.subtitleBottom,
        maxWidth: 1680,
        textAlign: "center",
        padding: "8px 26px 9px",
        borderRadius: 8,
        background: "rgba(18, 20, 26, 0.86)",
        border: "1px solid rgba(255, 255, 255, 0.16)",
        boxShadow: "0 8px 24px rgba(0, 0, 0, 0.24)",
        fontFamily: STUDIO_FONTS.sans,
        fontWeight: 600,
        fontSize: 33,
        lineHeight: 1.36,
        letterSpacing: 1.2,
        color: "#FBF9F4",
      }}
    >
      {text}
    </div>
  </AbsoluteFill>
);

/**
 * FPS-agnostic smooth push/slide transition container.
 * Uses `durationSec` converted through `useVideoConfig().fps` (default 0.40s).
 */
export const PushSlideTransition: React.FC<{
  enterDurationSec?: number;
  exitStartSec?: number;
  exitDurationSec?: number;
  /** Optional explicit frame overrides when driven directly by frame timeline */
  enterFrames?: number;
  exitStartFrame?: number;
  exitFrames?: number;
  direction?: "left" | "right" | "up";
  distancePx?: number;
  children: React.ReactNode;
}> = ({
  enterDurationSec = STUDIO_LAYOUT.defaultTransitionSec,
  exitStartSec,
  exitDurationSec = STUDIO_LAYOUT.defaultTransitionSec,
  enterFrames,
  exitStartFrame,
  exitFrames,
  direction = "left",
  distancePx = 1920,
  children,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const resolvedEnterF = enterFrames ?? Math.max(1, Math.round(enterDurationSec * fps));
  const resolvedExitF = exitFrames ?? Math.max(1, Math.round(exitDurationSec * fps));
  const resolvedExitStartF =
    exitStartFrame ?? (exitStartSec !== undefined ? Math.round(exitStartSec * fps) : undefined);

  const enterP =
    resolvedEnterF > 0
      ? interpolate(frame, [0, resolvedEnterF], [0, 1], { ...CLAMP, easing: Easing.out(Easing.cubic) })
      : 1;
  const exitP =
    resolvedExitStartF !== undefined
      ? interpolate(frame, [resolvedExitStartF, resolvedExitStartF + resolvedExitF], [0, 1], {
          ...CLAMP,
          easing: Easing.in(Easing.cubic),
        })
      : 0;

  const sign = direction === "right" ? -1 : 1;
  const offset = (1 - enterP) * distancePx * sign - exitP * distancePx * sign;
  const transform =
    direction === "up"
      ? `translate3d(0, ${offset.toFixed(1)}px, 0)`
      : `translate3d(${offset.toFixed(1)}px, 0, 0)`;

  return <AbsoluteFill style={{ transform }}>{children}</AbsoluteFill>;
};

export type SpeakerStageMode = "video" | "prop_centerpiece" | "desk_ambient";

/**
 * Decoupled bottom-layer speaker stage supporting both on-camera / hands footage and faceless fallback modes.
 * Replaces the deprecated dashed placeholder card (BC-56).
 *
 * Modes:
 * - `video`: Real on-camera speaking clip or first-person overhead desk hands B-roll (`videoSrc`).
 * - `prop_centerpiece`: Faceless Option B (dark desk plate + hero physical cutout prop centered, safe up to ~5s).
 * - `desk_ambient`: Faceless Option A (clean dark studio desk ambient plate, recommended <= 2.5–3.0s).
 *
 * Strictly maintains `scale >= 1.0` across all frames (R5 / BC-66) and supports `brightness` compensation
 * when foreground overlays (cards/split panels) enter (BC-67 / BC-70).
 */
export const SpeakerStageSlot: React.FC<{
  mode: SpeakerStageMode;
  bgImageSrc?: string;
  videoSrc?: string;
  videoStartFromSec?: number;
  videoMuted?: boolean;
  centerPropSrc?: string;
  centerPropWidthPx?: number;
  centerPropBottomPx?: number;
  panX?: number;
  panY?: number;
  scale?: number;
  brightness?: number;
  contrast?: number;
  vignetteOpacity?: number;
  children?: React.ReactNode;
}> = ({
  mode,
  bgImageSrc,
  videoSrc,
  videoStartFromSec = 0,
  videoMuted = true,
  centerPropSrc,
  centerPropWidthPx = 460,
  centerPropBottomPx = 180,
  panX = 0,
  panY = 0,
  scale = 1.0,
  brightness = 1.0,
  contrast = 1.04,
  vignetteOpacity = 0.42,
  children,
}) => {
  const { fps } = useVideoConfig();
  const safeScale = Math.max(1.0, scale);
  const startFromFrames = Math.max(0, Math.round(videoStartFromSec * fps));

  return (
    <AbsoluteFill style={{ background: STUDIO_COLORS.obsidian, overflow: "hidden" }}>
      <AbsoluteFill
        style={{
          transform: `translate3d(${panX.toFixed(2)}px, ${panY.toFixed(2)}px, 0) scale(${safeScale.toFixed(4)})`,
          transformOrigin: "center center",
          filter: `brightness(${brightness.toFixed(3)}) contrast(${contrast.toFixed(3)})`,
        }}
      >
        {mode === "video" && videoSrc ? (
          <OffthreadVideo
            src={staticFile(videoSrc)}
            startFrom={startFromFrames}
            muted={videoMuted}
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        ) : bgImageSrc ? (
          <Img
            src={staticFile(bgImageSrc)}
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        ) : (
          <AbsoluteFill
            style={{
              background:
                "radial-gradient(ellipse 80% 70% at 30% 35%, #231D30 0%, #101118 55%, #07080B 100%)",
            }}
          />
        )}

        {mode === "prop_centerpiece" && centerPropSrc && (
          <div
            style={{
              position: "absolute",
              left: "50%",
              bottom: Math.max(STUDIO_LAYOUT.subtitleSafeBottomPx + 20, centerPropBottomPx),
              transform: "translateX(-50%)",
              width: centerPropWidthPx,
              pointerEvents: "none",
              filter: "drop-shadow(0 28px 44px rgba(0, 0, 0, 0.72))",
            }}
          >
            <Img
              src={staticFile(centerPropSrc)}
              style={{ width: "100%", height: "auto", display: "block" }}
            />
          </div>
        )}
      </AbsoluteFill>

      {vignetteOpacity > 0 && (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            background: `radial-gradient(ellipse 78% 72% at 50% 48%, transparent 45%, rgba(0,0,0,${vignetteOpacity.toFixed(2)}) 100%)`,
          }}
        />
      )}
      {children}
    </AbsoluteFill>
  );
};
