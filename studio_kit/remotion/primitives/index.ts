/**
 * Parameterized 30 fps Remotion Optical & Kinetic Primitives (v2.0).
 *
 * Brand-agnostic, FPS-agnostic components built with hard R1–R6, B7, and B9 invariants baked in.
 */

export {
  MonotonicAnchorCamera,
  computeMonotonicAnchorScale,
  type MonotonicAnchorCameraProps,
} from "./MonotonicAnchorCamera";

export {
  PincushionScanlineShell,
  type PincushionScanlineShellProps,
} from "./PincushionScanlineShell";

export {
  OpticalBloomCard,
  type OpticalBloomCardProps,
} from "./OpticalBloomCard";

export {
  DualClipHighlightText,
  type DualClipHighlightTextProps,
} from "./DualClipHighlightText";

export {
  InPlaceCounterReveal,
  MatteLaidPaperBackdrop,
  type InPlaceCounterRevealProps,
  type MatteLaidPaperBackdropProps,
} from "./InPlaceCounterReveal";

export {
  PitchBlackSplitCard,
  computeSplitPanelProgress,
  type PitchBlackSplitCardProps,
  type SplitCardParagraph,
} from "./PitchBlackSplitCard";

export {
  OpposingConvergenceRail,
  type OpposingConvergenceRailProps,
  type ConvergenceStation,
  type TitleOverPropStation,
  type CardBesideFrameStation,
} from "./OpposingConvergenceRail";

export {
  CharVerticalRiseLine,
  computeClampedCharSchedule,
  type CharVerticalRiseLineProps,
  type CharRiseItem,
  type ComputedCharTiming,
} from "./CharVerticalRiseLine";

export {
  OpticalPaperZoom,
  type OpticalPaperZoomProps,
  type OpticalHighlightBox,
  type ChromaticAberrationConfig,
} from "./OpticalPaperZoom";
