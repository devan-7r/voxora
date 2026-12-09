import { AlertTriangle, AudioLines, HeartHandshake, Lightbulb, RotateCcw } from "lucide-react";
import type { VoxoraReport } from "../types";

interface ReportViewProps {
  report: VoxoraReport;
  onReset: () => void;
  onRecordAgain?: () => void;
}

const NOT_ENOUGH = "Not enough voice data.";

function getCompactStatus(report: VoxoraReport): {
  label: "Complete" | "Partial" | "Limited";
  className: "complete" | "partial" | "limited";
} {
  if (report.overall_status === "success") {
    return { label: "Complete", className: "complete" };
  }
  const failedCount = report.failed_or_unavailable_sections?.length ?? 0;
  if (failedCount >= 3 || report.overall_status === "failed") {
    return {
      label: failedCount === 0 ? "Limited" : "Partial",
      className: failedCount >= 3 ? "limited" : "partial",
    };
  }
  return { label: "Partial", className: "partial" };
}

function buildSpeechGreeting(report: VoxoraReport): string {
  const ui = report.ui_report;
  if (report.failed_or_unavailable_sections?.length) {
    return "Good try! Speak a bit closer next time 🎙️";
  }
  const wpm = ui.speech_analysis.speaking_rate_wpm ?? 0;
  const varHz = ui.pitch_analysis.pitch_variation_hz ?? 0;
  const hnr = ui.voice_quality.hnr_db ?? 0;

  if (varHz >= 25 && hnr >= 11 && wpm >= 110 && wpm <= 175) {
    return "You sound like a singer! 🎤";
  }
  if (wpm >= 110 && wpm <= 175 && (hnr >= 9 || varHz >= 15)) {
    return "Well done! Smooth & clear voice 👏";
  }
  if (wpm > 175) {
    return "Great energy! Lively & expressive pace ⚡";
  }
  if (wpm > 0 && wpm < 110) {
    return "Calm & steady! Nice clear control 👍";
  }
  return "Great job! Natural & clear delivery ✨";
}

function buildFallbackMikeParagraph(report: VoxoraReport): string {
  const ui = report.ui_report;
  const good = ui.voice_strengths?.[0]
    ? ui.voice_strengths[0].replace(/\.$/, "") + "."
    : "Clear voice capture completed.";
  const next = report.failed_or_unavailable_sections?.length
    ? "Record closer to the mic in a quiet room."
    : ui.areas_to_improve?.[0]
    ? ui.areas_to_improve[0].replace(/\.$/, "") + "."
    : "Keep your pace relaxed for wellness support.";
  return `${good} ${next}`;
}

export function ReportView({ report, onReset, onRecordAgain }: ReportViewProps) {
  const ui = report.ui_report;
  const status = getCompactStatus(report);
  const alert = report.recording_alert;

  if (alert?.type === "too_noisy") {
    return (
      <div className="single-report-wrap">
        <article className="glass-panel single-report-card">
          <header className="report-card-head">
            <div className="report-head-left">
              <div className="report-wave-badge alert-warn">
                <AlertTriangle size={17} strokeWidth={2.3} />
              </div>
              <h2 className="report-card-title">Too Noisy</h2>
            </div>
            <span className="report-status-pill partial">Retry</span>
          </header>

          <div className="alert-banner warn">
            <p className="alert-banner-title">
              Too noisy, let&apos;s record another session.
            </p>
            <p className="alert-banner-copy">
              {alert.message}
            </p>
          </div>

          <footer className="report-card-footer">
            <span>Duration: {report.recording_duration_seconds}s</span>
            <span>Analyzed: {report.processing_time_seconds}s</span>
            <span>Quiet space recommended</span>
          </footer>
        </article>

        <button
          type="button"
          className="glass-action-btn primary"
          onClick={onRecordAgain ?? onReset}
        >
          <RotateCcw size={17} />
          Record Another Session
        </button>
      </div>
    );
  }

  const isDoctorAlert = alert?.type === "pitch_out_of_range";

  const greeting = isDoctorAlert
    ? alert.title
    : ui.mike_report?.greeting || buildSpeechGreeting(report);

  const intro = isDoctorAlert
    ? alert.message
    : ui.mike_report?.intro ||
      `${report.recording_duration_seconds}s summary from Voxora's six AI specialists.`;

  const feedbackParagraph =
    ui.mike_report?.feedback_paragraph || buildFallbackMikeParagraph(report);

  const improvementTip = isDoctorAlert
    ? alert.feedback ||
      "Rest your voice, stay hydrated, and consult a doctor for a clinical evaluation."
    : ui.mike_report?.improvement_tip ||
      ui.personalized_feedback?.suggestions?.[0] ||
      "Practice speaking at a steady pace in a quiet room.";

  const paceValue =
    ui.speech_analysis.available && ui.speech_analysis.speaking_rate_wpm !== null
      ? `${Math.round(ui.speech_analysis.speaking_rate_wpm)} WPM`
      : NOT_ENOUGH;

  const clarityLabel = ui.voice_quality.recording_quality_label
    ? ui.voice_quality.recording_quality_label.replace(/_/g, " ")
    : null;
  const clarityValue =
    ui.voice_quality.available && ui.voice_quality.hnr_db !== null
      ? `${clarityLabel ? `${clarityLabel} · ` : ""}${ui.voice_quality.hnr_db} dB HNR`
      : clarityLabel || NOT_ENOUGH;

  const pitchValue =
    ui.pitch_analysis.available && ui.pitch_analysis.average_pitch_hz !== null
      ? `${Math.round(ui.pitch_analysis.average_pitch_hz)} Hz (${Math.round(
          ui.pitch_analysis.minimum_pitch_hz ?? 0
        )}–${Math.round(ui.pitch_analysis.maximum_pitch_hz ?? 0)})`
      : NOT_ENOUGH;

  const qualityValue =
    ui.voice_quality.available &&
    ui.voice_quality.jitter_local_percent !== null &&
    ui.voice_quality.shimmer_local_percent !== null
      ? `Jitter ${ui.voice_quality.jitter_local_percent}% · Shimmer ${ui.voice_quality.shimmer_local_percent}%`
      : NOT_ENOUGH;

  const pausesValue =
    ui.speech_analysis.available && ui.speech_analysis.number_of_pauses !== null
      ? `${ui.speech_analysis.number_of_pauses} pauses (${ui.speech_analysis.total_pause_duration_seconds ?? 0}s)`
      : NOT_ENOUGH;

  const breathingValue =
    ui.breathing_analysis.available &&
    ui.breathing_analysis.low_energy_interval_count !== null
      ? `${ui.breathing_analysis.low_energy_interval_count} quiet gaps (not breaths)`
      : NOT_ENOUGH;

  const insights = [
    { label: "Speaking Pace", value: paceValue },
    { label: "Voice Clarity", value: clarityValue },
    { label: "Pitch", value: pitchValue },
    { label: "Voice Quality", value: qualityValue },
    { label: "Pauses", value: pausesValue },
    { label: "Breathing Obs.", value: breathingValue },
  ];

  return (
    <div className="single-report-wrap">
      <article className="glass-panel single-report-card">
        <header className="report-card-head">
          <div className="report-head-left">
            <div className={`report-wave-badge ${isDoctorAlert ? "alert-doctor" : ""}`}>
              {isDoctorAlert ? (
                <HeartHandshake size={17} strokeWidth={2.3} />
              ) : (
                <AudioLines size={17} strokeWidth={2.3} />
              )}
            </div>
            <h2 className="report-card-title">Your Voxora Report</h2>
          </div>
          <span
            className={`report-status-pill ${
              isDoctorAlert ? "limited" : status.className
            }`}
          >
            {isDoctorAlert ? "Checkup Advised" : status.label}
          </span>
        </header>

        {isDoctorAlert ? (
          <div className="alert-banner doctor">
            <p className="alert-banner-title">{greeting}</p>
            <p className="alert-banner-copy">{intro}</p>
          </div>
        ) : (
          <div className="mike-greeting-block">
            <p className="mike-greeting-line">{greeting}</p>
            <p className="mike-intro-line">{intro}</p>
          </div>
        )}

        <div className="insights-grid">
          {insights.map((item) => (
            <div key={item.label} className="insight-subpanel">
              <div className="insight-label">{item.label}</div>
              <div
                className={`insight-value ${
                  item.value === NOT_ENOUGH ? "unavailable" : ""
                }`}
                style={{
                  textTransform:
                    item.label === "Voice Clarity" && item.value !== NOT_ENOUGH
                      ? "capitalize"
                      : undefined,
                }}
              >
                {item.value}
              </div>
            </div>
          ))}
        </div>

        <div className="mike-feedback-emphasis">
          <div className="mike-feedback-heading">Mike&apos;s Feedback</div>
          <p className="mike-feedback-copy">{feedbackParagraph}</p>
        </div>

        <div className="improvement-tip-strip">
          <Lightbulb size={16} className="tip-icon" />
          <p className="tip-text">{improvementTip}</p>
        </div>

        <footer className="report-card-footer">
          <span>Duration: {report.recording_duration_seconds}s</span>
          <span>Analyzed: {report.processing_time_seconds}s</span>
          <span>{isDoctorAlert ? "Acoustic screening, not diagnosis" : "Wellness support only"}</span>
        </footer>
      </article>

      <button type="button" className="glass-action-btn" onClick={onReset}>
        <RotateCcw size={17} />
        Back to Voxora
      </button>
    </div>
  );
}
