import { useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import { Capacitor } from "@capacitor/core";
import { StatusBar, Style } from "@capacitor/status-bar";
import {
  AudioLines,
  BookOpen,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  FileAudio,
  Languages,
  Mic,
  RefreshCw,
  Search,
  Upload,
} from "lucide-react";
import {
  buildApiUrl,
  RECORDING_DURATION_SECONDS,
  UPLOAD_TIMEOUT_MS,
} from "./config";
import { READ_LANGUAGES, READ_PASSAGES } from "./passages";
import {
  startVoiceRecording,
  type RecordedAudio,
  type RecorderSession,
} from "./audioRecorder";
import { MicrophoneAnalysisStage } from "./components/MicrophoneAnalysisStage";
import { ReportView } from "./components/ReportView";
import type { RecordingMode, Screen, VoxoraReport } from "./types";

const IDLE_BARS = Array.from({ length: 28 }, (_, idx) => {
  const x = idx / 27;
  return 0.14 + 0.18 * Math.sin(Math.PI * x);
});

const MAX_UPLOAD_SIZE_BYTES = 25 * 1024 * 1024;
const ALLOWED_AUDIO_EXTS = [
  ".wav",
  ".mp3",
  ".m4a",
  ".ogg",
  ".webm",
  ".aac",
  ".flac",
  ".mp4",
  ".3gp",
];

function triggerSoftHaptic() {
  if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
    navigator.vibrate(10);
  }
}

export default function App() {
  const [screen, setScreen] = useState<Screen>("home");
  const [mode, setMode] = useState<RecordingMode>("read");
  const [languageCode, setLanguageCode] = useState<string>("en");
  const [langPickerOpen, setLangPickerOpen] = useState(false);
  const [langQuery, setLangQuery] = useState("");
  const [passageIdx, setPassageIdx] = useState(0);

  const [isRecording, setIsRecording] = useState(false);
  const [secondsLeft, setSecondsLeft] = useState(RECORDING_DURATION_SECONDS);
  const [waveformBars, setWaveformBars] = useState<number[]>(IDLE_BARS);
  const [livePitchHz, setLivePitchHz] = useState<number | null>(null);
  const [recordError, setRecordError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [analysisPhase, setAnalysisPhase] = useState<
    "analyzing" | "revealing" | "complete"
  >("analyzing");
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [report, setReport] = useState<VoxoraReport | null>(null);
  const [pendingAudio, setPendingAudio] = useState<RecordedAudio | null>(null);

  const recorderRef = useRef<RecorderSession | null>(null);
  const timerRef = useRef<number | null>(null);
  const stopTriggeredRef = useRef(false);

  useEffect(() => {
    if (Capacitor.isNativePlatform()) {
      void StatusBar.setStyle({ style: Style.Light }).catch(() => {});
      void StatusBar.setBackgroundColor({ color: "#F2F4F7" }).catch(() => {});
    }
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      recorderRef.current?.cancel();
    };
  }, []);

  const passagesForLanguage = useMemo(
    () => READ_PASSAGES.filter((p) => p.languageCode === languageCode),
    [languageCode]
  );
  const activePassages =
    passagesForLanguage.length > 0 ? passagesForLanguage : READ_PASSAGES;
  const currentPassage = activePassages[passageIdx % activePassages.length];
  const currentLanguage =
    READ_LANGUAGES.find((l) => l.code === languageCode) ?? READ_LANGUAGES[0];
  const filteredLanguages = useMemo(() => {
    const q = langQuery.trim().toLowerCase();
    if (!q) return READ_LANGUAGES;
    return READ_LANGUAGES.filter(
      (l) =>
        l.label.toLowerCase().includes(q) ||
        l.nativeLabel.toLowerCase().includes(q) ||
        l.code.toLowerCase().includes(q)
    );
  }, [langQuery]);

  const openMode = (selectedMode: RecordingMode) => {
    triggerSoftHaptic();
    setMode(selectedMode);
    setLangPickerOpen(false);
    setLangQuery("");
    setRecordError(null);
    setUploadError(null);
    setAnalysisError(null);
    setReport(null);
    setPendingAudio(null);
    setSelectedFile(null);
    setSecondsLeft(RECORDING_DURATION_SECONDS);
    setWaveformBars(IDLE_BARS);
    setLivePitchHz(null);
    setScreen(selectedMode === "upload" ? "upload" : "record");
  };

  const goHome = () => {
    triggerSoftHaptic();
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    recorderRef.current?.cancel();
    recorderRef.current = null;
    setIsRecording(false);
    setLivePitchHz(null);
    setRecordError(null);
    setUploadError(null);
    setAnalysisError(null);
    setPendingAudio(null);
    setSelectedFile(null);
    setReport(null);
    setScreen("home");
  };

  const uploadAndAnalyze = async (
    audio: RecordedAudio,
    recordingMode: RecordingMode
  ) => {
    setScreen("analysis");
    setAnalysisPhase("analyzing");
    setAnalysisError(null);
    setReport(null);

    const formData = new FormData();
    formData.append("audio", audio.blob, audio.filename);
    formData.append("mode", recordingMode);
    if (audio.durationSeconds > 0) {
      formData.append("duration", String(audio.durationSeconds));
    }
    formData.append(
      "session_metadata",
      JSON.stringify({
        platform: Capacitor.getPlatform(),
        mode: recordingMode,
        language: recordingMode === "read" ? languageCode : undefined,
        passage_id: recordingMode === "read" ? currentPassage.id : undefined,
        passage_title:
          recordingMode === "read" ? currentPassage.title : undefined,
      })
    );

    const controller = new AbortController();
    const timeoutId = window.setTimeout(
      () => controller.abort(),
      UPLOAD_TIMEOUT_MS
    );

    const targetUrl = buildApiUrl("/api/analyze");
    try {
      const response = await fetch(targetUrl, {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });

      if (!response.ok) {
        let message = `Server returned error (${response.status}).`;
        try {
          const payload = (await response.json()) as { detail?: string };
          if (payload?.detail) message = payload.detail;
        } catch {
          // keep fallback
        }
        throw new Error(message);
      }

      const data = (await response.json()) as VoxoraReport;
      setReport(data);
      setAnalysisPhase("revealing");

      window.setTimeout(() => {
        setAnalysisPhase("complete");
      }, 1100);
    } catch (err) {
      const rawMsg = err instanceof Error ? err.message : "";
      const isNetworkFail =
        err instanceof TypeError || /failed to fetch|network/i.test(rawMsg);
      const message =
        err instanceof DOMException && err.name === "AbortError"
          ? "Analysis timed out due to slow network or server response. Tap Retry Analysis without recording again."
          : isNetworkFail
          ? `Could not reach the Voxora backend (${targetUrl || "/api/analyze"}). Start the backend server and check network access, then tap Retry Analysis.`
          : rawMsg || "Unable to connect to the Voxora backend.";
      setAnalysisError(message);
    } finally {
      window.clearTimeout(timeoutId);
    }
  };

  const finishRecording = async () => {
    if (stopTriggeredRef.current) return;
    stopTriggeredRef.current = true;

    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }

    const activeSession = recorderRef.current;
    recorderRef.current = null;
    setIsRecording(false);
    setLivePitchHz(null);
    setWaveformBars(IDLE_BARS);

    if (!activeSession) return;

    try {
      const recorded = await activeSession.stop();
      setPendingAudio(recorded);
      await uploadAndAnalyze(recorded, mode);
    } catch (err) {
      setRecordError(
        err instanceof Error
          ? err.message
          : "Recording failed. Please try again."
      );
    }
  };

  const handleStartRecording = async () => {
    if (isRecording) return;
    triggerSoftHaptic();
    setRecordError(null);
    setLivePitchHz(null);
    stopTriggeredRef.current = false;

    try {
      const session = await startVoiceRecording((telemetry) => {
        setWaveformBars(telemetry.bars);
        setLivePitchHz(telemetry.pitchHz);
      });
      recorderRef.current = session;
      setIsRecording(true);
      setSecondsLeft(RECORDING_DURATION_SECONDS);

      const startedAt = Date.now();
      timerRef.current = window.setInterval(() => {
        const elapsedSec = Math.floor((Date.now() - startedAt) / 1000);
        const remaining = Math.max(0, RECORDING_DURATION_SECONDS - elapsedSec);
        setSecondsLeft(remaining);
        if (remaining <= 0) {
          void finishRecording();
        }
      }, 200);
    } catch (err) {
      setIsRecording(false);
      setRecordError(
        err instanceof Error
          ? err.message
          : "Could not start recording. Please check microphone permissions."
      );
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    setUploadError(null);
    const file = event.target.files?.[0] ?? null;
    if (!file) {
      setSelectedFile(null);
      return;
    }

    const lowerName = (file.name || "").toLowerCase();
    const dotIdx = lowerName.lastIndexOf(".");
    const ext = dotIdx >= 0 ? lowerName.slice(dotIdx) : "";
    const mime = (file.type || "").toLowerCase();
    const isAudioMime =
      !mime ||
      mime.startsWith("audio/") ||
      mime === "video/webm" ||
      mime === "video/mp4" ||
      mime === "application/octet-stream";

    if (!ALLOWED_AUDIO_EXTS.includes(ext) || !isAudioMime) {
      setUploadError(
        "Invalid format. Please upload a valid audio file (WAV, MP3, M4A, OGG, WebM, AAC, or FLAC)."
      );
      setSelectedFile(null);
      event.target.value = "";
      return;
    }

    if (file.size === 0) {
      setUploadError("Invalid format. Selected audio file is empty.");
      setSelectedFile(null);
      return;
    }
    if (file.size > MAX_UPLOAD_SIZE_BYTES) {
      setUploadError("File exceeds maximum allowed size of 25 MB.");
      setSelectedFile(null);
      return;
    }
    setSelectedFile(file);
  };

  const handleAnalyzeUpload = async () => {
    if (!selectedFile) return;
    triggerSoftHaptic();
    const audioPayload: RecordedAudio = {
      blob: selectedFile,
      filename: selectedFile.name || "uploaded_audio.wav",
      durationSeconds: 0,
      mimeType: selectedFile.type || "audio/wav",
    };
    setPendingAudio(audioPayload);
    await uploadAndAnalyze(audioPayload, "upload");
  };

  return (
    <>
      <div className="ambient-backdrop" aria-hidden="true">
        <div className="ambient-orb top" />
        <div className="ambient-orb bottom" />
      </div>

      <div className="app-shell">
        {screen !== "home" && (
          <header className="top-bar">
            <button
              type="button"
              className="glass-back-btn"
              onClick={goHome}
              aria-label="Back to Home"
            >
              <ChevronLeft size={18} />
              Back
            </button>
          </header>
        )}

        {screen === "home" && (
          <main className="home-screen">
            <div className="home-header">
              <div className="brand-chip">
                <span className="brand-wave-dot">
                  <AudioLines size={15} strokeWidth={2.4} />
                </span>
                <span className="brand-name">Voxora</span>
              </div>
              <h1 className="home-headline">
                Understand your voice. Improve naturally.
              </h1>
            </div>

            <div className="glass-dashboard-list">
              <button
                type="button"
                className="glass-panel glass-mode-card"
                onClick={() => openMode("read")}
              >
                <div className="mode-glass-icon">
                  <BookOpen size={24} strokeWidth={2} />
                  <span className="mode-mini-mic">
                    <Mic size={10} strokeWidth={2.5} />
                  </span>
                </div>
                <div className="mode-card-content">
                  <div className="mode-card-top">
                    <h2 className="mode-card-title">Read &amp; Speak</h2>
                    <span className="duration-float-pill">30s</span>
                  </div>
                  <p className="mode-card-desc">
                    Read a passage aloud in multiple languages for 30 seconds.
                  </p>
                </div>
                <span className="mode-arrow-btn" aria-hidden="true">
                  <ChevronRight size={17} />
                </span>
              </button>

              <button
                type="button"
                className="glass-panel glass-mode-card"
                onClick={() => openMode("free_speech")}
              >
                <div className="mode-glass-icon">
                  <Mic size={24} strokeWidth={2.1} />
                </div>
                <div className="mode-card-content">
                  <div className="mode-card-top">
                    <h2 className="mode-card-title">Speak Freely</h2>
                    <span className="duration-float-pill">30s</span>
                  </div>
                  <p className="mode-card-desc">
                    Talk naturally about anything for 30 seconds.
                  </p>
                </div>
                <span className="mode-arrow-btn" aria-hidden="true">
                  <ChevronRight size={17} />
                </span>
              </button>

              <button
                type="button"
                className="glass-panel glass-mode-card"
                onClick={() => openMode("upload")}
              >
                <div className="mode-glass-icon">
                  <Upload size={23} strokeWidth={2.1} />
                </div>
                <div className="mode-card-content">
                  <div className="mode-card-top">
                    <h2 className="mode-card-title">Upload Recording</h2>
                    <span className="duration-float-pill">Audio</span>
                  </div>
                  <p className="mode-card-desc">
                    Upload an existing voice file to get Mike&apos;s feedback report.
                  </p>
                </div>
                <span className="mode-arrow-btn" aria-hidden="true">
                  <ChevronRight size={17} />
                </span>
              </button>
            </div>

            <p className="home-footnote">
              Experimental voice wellness support, not a medical diagnostic tool.
            </p>
          </main>
        )}

        {screen === "record" && (
          <main className="record-screen">
            <section className="glass-panel prompt-glass-card">
              {mode === "read" ? (
                <>
                  <div className="prompt-header">
                    <span className="prompt-tag">
                      Read &amp; Speak · {(passageIdx % activePassages.length) + 1}/{activePassages.length}
                    </span>
                    {!isRecording && (
                      <div className="prompt-actions">
                        <button
                          type="button"
                          className="lang-trigger-btn"
                          onClick={() => {
                            triggerSoftHaptic();
                            setLangPickerOpen((prev) => !prev);
                          }}
                          aria-expanded={langPickerOpen}
                          aria-label="Select reading language"
                        >
                          <Languages size={14} />
                          {currentLanguage.nativeLabel}
                          <ChevronDown size={13} />
                        </button>
                        <button
                          type="button"
                          className="passage-cycle-pill"
                          onClick={() => {
                            triggerSoftHaptic();
                            setPassageIdx((prev) => (prev + 1) % activePassages.length);
                          }}
                        >
                          <RefreshCw size={12} />
                          Next
                        </button>
                      </div>
                    )}
                  </div>

                  {!isRecording && langPickerOpen && (
                    <div className="lang-dropdown-panel">
                      <div className="lang-search-box">
                        <Search size={14} />
                        <input
                          type="text"
                          className="lang-search-input"
                          placeholder="Search language..."
                          value={langQuery}
                          onChange={(e) => setLangQuery(e.target.value)}
                          autoFocus
                        />
                      </div>
                      <div className="lang-vertical-list" role="listbox" aria-label="Reading languages">
                        {filteredLanguages.map((lang) => (
                          <button
                            key={lang.code}
                            type="button"
                            role="option"
                            aria-selected={languageCode === lang.code}
                            className={`lang-vertical-item ${languageCode === lang.code ? "active" : ""}`}
                            onClick={() => {
                              triggerSoftHaptic();
                              setLanguageCode(lang.code);
                              setPassageIdx(0);
                              setLangPickerOpen(false);
                              setLangQuery("");
                            }}
                          >
                            <span>
                              {lang.nativeLabel}{" "}
                              <span className="lang-english-sub">· {lang.label}</span>
                            </span>
                            {languageCode === lang.code && <Check size={14} />}
                          </button>
                        ))}
                        {filteredLanguages.length === 0 && (
                          <span style={{ fontSize: "0.8rem", color: "var(--text-secondary)", padding: "6px 8px" }}>
                            No matching language found.
                          </span>
                        )}
                      </div>
                    </div>
                  )}

                  <h2 className="passage-heading">{currentPassage.title}</h2>
                  <p className="passage-body">{currentPassage.text}</p>
                </>
              ) : (
                <>
                  <div className="prompt-header">
                    <span className="prompt-tag">Speak Freely</span>
                  </div>
                  <p className="free-prompt-body">
                    Speak naturally about anything. Share your thoughts, describe
                    your day or talk about something interesting.
                  </p>
                </>
              )}
            </section>

            <section className="glass-panel recording-glass-deck">
              <div className="countdown-block">
                <div className={`countdown-digits ${isRecording ? "active" : ""}`}>
                  00:{String(secondsLeft).padStart(2, "0")}
                </div>
                <div className="countdown-sub">
                  {isRecording
                    ? "Stops automatically at 30 seconds"
                    : "Tap microphone to record 30 seconds"}
                </div>
              </div>

              <div className="waveform-capsule" aria-hidden="true">
                {waveformBars.map((level, idx) => (
                  <span
                    key={idx}
                    className={`wave-bar ${isRecording ? "live" : ""}`}
                    style={{ height: `${Math.max(6, Math.round(level * 58))}px` }}
                  />
                ))}
              </div>

              {isRecording && (
                <span className={`pitch-telemetry-pill ${livePitchHz ? "" : "muted"}`}>
                  {livePitchHz
                    ? `Live Pitch · ${livePitchHz} Hz`
                    : "Listening for your voice..."}
                </span>
              )}

              <div className="ios-mic-control-wrap">
                {isRecording && <span className="ios-mic-aura" />}
                <button
                  type="button"
                  className={`ios-mic-button ${isRecording ? "is-active" : ""}`}
                  onClick={() => void handleStartRecording()}
                  disabled={isRecording}
                  aria-label={isRecording ? "Recording in progress" : "Start 30-second recording"}
                >
                  <Mic size={30} strokeWidth={2.2} />
                </button>
              </div>

              <span className="ios-mic-caption">
                {isRecording ? "Listening naturally..." : "Start Recording"}
              </span>

              {recordError && <div className="glass-error-box">{recordError}</div>}
            </section>
          </main>
        )}

        {screen === "upload" && (
          <main className="upload-screen">
            <section className="glass-panel upload-card">
              <div className="prompt-header" style={{ marginBottom: 0 }}>
                <span className="prompt-tag">Upload Recording</span>
              </div>
              <p className="free-prompt-body">
                Select a voice recording (WAV, MP3, M4A, OGG, or WebM) to analyze with Voxora&apos;s six AI specialists.
              </p>

              <label className="upload-dropzone">
                <input
                  type="file"
                  accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm,.aac,.flac,.mp4,.3gp"
                  onChange={handleFileChange}
                />
                <div className="upload-icon-ring">
                  <FileAudio size={24} />
                </div>
                <strong style={{ fontSize: "0.94rem" }}>
                  {selectedFile ? "Change Audio File" : "Choose Audio File"}
                </strong>
                <span style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                  Up to 25 MB · First 60s analyzed for fast feedback
                </span>
              </label>

              {selectedFile && (
                <div className="selected-file-chip">
                  <span className="selected-file-name">{selectedFile.name}</span>
                  <span className="selected-file-size">
                    {(selectedFile.size / (1024 * 1024) >= 0.1
                      ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB`
                      : `${Math.max(1, Math.round(selectedFile.size / 1024))} KB`)}
                  </span>
                </div>
              )}

              {uploadError && <div className="glass-error-box">{uploadError}</div>}

              <button
                type="button"
                className="analyze-upload-btn"
                disabled={!selectedFile}
                onClick={() => void handleAnalyzeUpload()}
              >
                <Upload size={18} />
                Analyze Recording
              </button>
            </section>
          </main>
        )}

        {screen === "analysis" && (
          <main>
            {!analysisError && <MicrophoneAnalysisStage phase={analysisPhase} />}

            {analysisError && (
              <div className="glass-panel" style={{ padding: 18, marginTop: 8 }}>
                <h2 style={{ margin: "0 0 8px", fontSize: "1.02rem" }}>
                  Could Not Complete Analysis
                </h2>
                <div className="glass-error-box">{analysisError}</div>
                {pendingAudio && (
                  <button
                    type="button"
                    className="glass-action-btn primary"
                    onClick={() => void uploadAndAnalyze(pendingAudio, mode)}
                  >
                    <RefreshCw size={16} />
                    Retry Analysis
                  </button>
                )}
                <button
                  type="button"
                  className="glass-action-btn"
                  onClick={() => openMode(mode)}
                >
                  {mode === "upload" ? "Choose Another File" : "Record Again"}
                </button>
              </div>
            )}

            {report && (
              <ReportView
                report={report}
                onReset={goHome}
                onRecordAgain={() => openMode(mode)}
              />
            )}
          </main>
        )}
      </div>
    </>
  );
}
