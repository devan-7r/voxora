import { Mic } from "lucide-react";

interface MicrophoneAnalysisStageProps {
  phase: "analyzing" | "revealing" | "complete";
}

export function MicrophoneAnalysisStage({ phase }: MicrophoneAnalysisStageProps) {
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
          <div className="mike-red-core">
            <Mic size={26} strokeWidth={2.2} />
          </div>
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
