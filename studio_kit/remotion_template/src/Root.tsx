import React from "react";
import { AbsoluteFill, Composition } from "remotion";
import { STUDIO_LAYOUT } from "../../remotion/DesignTokens";
import { SpeakerStageSlot, SubtitlePill } from "../../remotion/EditorialCanvas";

const EpisodeStarter: React.FC = () => {
  return (
    <AbsoluteFill>
      <SpeakerStageSlot mode="desk_ambient" scale={1.0} brightness={1.0} />
      <SubtitlePill text="Video-REA-Studio 30 fps Starter Composition" />
    </AbsoluteFill>
  );
};

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="EpisodeStarter"
      component={EpisodeStarter}
      durationInFrames={STUDIO_LAYOUT.fps * 5}
      fps={STUDIO_LAYOUT.fps}
      width={STUDIO_LAYOUT.width}
      height={STUDIO_LAYOUT.height}
    />
  );
};
