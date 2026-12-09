import { useEffect, useRef, useState } from "react";
import { Mic } from "lucide-react";
import processingAnimationUrl from "../assets/processing-animation.mp4";

interface MicrophoneAnalysisStageProps {
  phase: "analyzing" | "revealing" | "complete";
}

export function MicrophoneAnalysisStage({ phase }: MicrophoneAnalysisStageProps) {
  const [videoFailed, setVideoFailed] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    const el = videoRef.current;
    if (!el || videoFailed) return;
    if (phase === "analyzing" || phase === "revealing") {
      void el.play().catch(() => {});
    } else {
      el.pause();
    }
  }, [phase, videoFailed]);

  const stageClass =
    phase === "analyzing"
      ? "analyzing"
      : phase === "revealing"
      ? "revealing"
      : "faded";

  return (
    <div className={`mike-stage ${stageClass}`} aria-live="polite">
      <div className="mike-orbit">
        {phase === "analyzing" && (
          <>
            <span className="mike-wave-ring" />
            <span className="mike-wave-ring r2" />
            <span className="mike-wave-ring r3" />
          </>
        )}
        <div className="mike-glass-circle">
          {!videoFailed ? (
            <video
              ref={videoRef}
              className="mike-anim-video"
              src={processingAnimationUrl}
              autoPlay
              loop
              muted
              playsInline
              preload="auto"
              onError={() => setVideoFailed(true)}
              aria-hidden="true"
            />
          ) : (
            <div className="mike-red-core">
              <Mic size={26} strokeWidth={2.2} />
            </div>
          )}
        </div>
      </div>

      {phase === "analyzing" ? (
        <>
          <p className="mike-status-text">Mike is understanding your voice...</p>
          <p className="mike-sub-text">Analyzing with six Voxora AI specialists</p>
        </>
      ) : null}
    </div>
  );
}
