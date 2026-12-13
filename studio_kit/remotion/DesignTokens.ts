/**
 * Video-REA-Studio Generic Production Design Tokens (v2.0).
 *
 * Open-source, brand-agnostic defaults aligned with:
 * - Default frame rate: 30 fps (all motion components must read `useVideoConfig().fps`)
 * - B7 readability floor: info text >= 26px, secondary label >= 20px at 1080p
 * - Subtitle safe bottom clearance: >= 116px
 * - Multiply highlighter ink: #CAC802 (true lemon yellow, zero orange washout; BC-57)
 * - H-31 functional typography roles (displaySerif / condensed / bodySans / mono / scriptAccent)
 *
 * Creators override theme colors/fonts per episode via their local style card JSON.
 */

export const STUDIO_COLORS = {
  // Neutral paper / light editorial space
  paperBg: "#F6F1E7",
  paperCard: "#FFFDF8",
  paperMuted: "#ECE5D7",
  coldPaperBg: "#B8B8B6",

  // Dark / optical studio space
  pitchBlack: "#050505",
  obsidian: "#0D0F14",
  slate: "#1F2430",

  // Ink hierarchy
  ink: "#16181F",
  inkSoft: "#4B505C",
  inkMuted: "#767B88",
  border: "rgba(22, 24, 31, 0.12)",
  borderStrong: "rgba(22, 24, 31, 0.22)",

  // Functional accents
  highlightYellow: "#CAC802",
  highlightMultiply: "#FCF902",
  vermilion: "#DE481C",
  crimson: "#E40212",
  terracotta: "#D95F35",
  amber: "#D9820B",
  goldTitle: "#C8AA6A",
  cobalt: "#2D64F6",
  indigo: "#4F5BF5",
  emerald: "#0E8C62",
} as const;

export const STUDIO_FONTS = {
  displaySerif: '"SoukouMincho", "Noto Serif SC", "Source Han Serif SC", "Songti SC", Georgia, serif',
  serif: '"Noto Serif SC", "Source Han Serif SC", "Songti SC", Georgia, serif',
  condensed: '"Noto Sans SC", "Microsoft YaHei", "PingFang SC", system-ui, sans-serif',
  sans: '"Noto Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif',
  bodyLight: '"Microsoft YaHei Light", "Noto Sans SC", "PingFang SC", system-ui, sans-serif',
  mono: '"JetBrains Mono", "Fira Code", "Cascadia Mono", Consolas, monospace',
  scriptAccent: '"Edwardian Script ITC", "Snell Roundhand", Georgia, serif',
} as const;

export const STUDIO_LAYOUT = {
  width: 1920,
  height: 1080,
  fps: 30,
  marginX: 80,
  headerTop: 44,
  subtitleBottom: 34,
  subtitleSafeBottomPx: 116,
  minInfoFontPx: 26,
  minSecondaryFontPx: 20,
  defaultTransitionSec: 0.4,
} as const;

export const CLAMP = {
  extrapolateLeft: "clamp" as const,
  extrapolateRight: "clamp" as const,
};
