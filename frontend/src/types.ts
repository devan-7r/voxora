export type RecordingMode = "read" | "free_speech" | "upload";

export type Screen = "home" | "record" | "upload" | "analysis";

export interface LanguageOption {
  code: string;
  label: string;
  nativeLabel: string;
}

export interface Passage {
  id: string;
  languageCode: string;
  title: string;
  text: string;
}

export interface AgentTraceItem {
  agent: string;
  status: string;
  duration_seconds?: number;
}

export interface TrainingExercise {
  name: string;
  duration: string;
  instructions: string;
}

export interface LowEnergyInterval {
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
}

export interface MikeReport {
  greeting: string;
  intro: string;
  feedback_paragraph: string;
  improvement_tip: string;
}

export interface UIReport {
  mike_report?: MikeReport;
  overall_summary: {
    summary: string;
    overall_status: string;
    key_observations: string[];
  };
  pitch_analysis: {
    available: boolean;
    average_pitch_hz: number | null;
    minimum_pitch_hz: number | null;
    maximum_pitch_hz: number | null;
    pitch_range_hz: number | null;
    pitch_variation_hz: number | null;
    explanation: string;
  };
  voice_quality: {
    available: boolean;
    jitter_local_percent: number | null;
    shimmer_local_percent: number | null;
    hnr_db: number | null;
    recording_quality_label: string | null;
    explanation: string;
  };
  speech_analysis: {
    available: boolean;
    language: string | null;
    total_words: number | null;
    speaking_duration_seconds: number | null;
    speaking_rate_wpm: number | null;
    number_of_pauses: number | null;
    total_pause_duration_seconds: number | null;
    transcription: string | null;
    explanation: string;
  };
  breathing_analysis: {
    available: boolean;
    low_energy_interval_count: number | null;
    low_energy_intervals: LowEnergyInterval[];
    explanation: string;
    limitations: string;
  };
  voice_strengths: string[];
  areas_to_improve: string[];
  personalized_feedback: {
    available: boolean;
    exercises: TrainingExercise[];
    suggestions: string[];
    reminder: string;
  };
  safety_and_reliability: {
    warnings: string[];
    passed_checks: string[];
    recommendations: string[];
    unavailable_sections: string[];
    medical_diagnosis: boolean;
    final_note: string;
  };
}

export interface RecordingAlert {
  type: "too_noisy" | "pitch_out_of_range";
  direction?: "high" | "low";
  title: string;
  message: string;
  feedback?: string;
}

export interface VoxoraReport {
  session_id: string;
  report_title: string;
  coordinator_agent: string;
  recording_mode: string;
  session_metadata: Record<string, unknown>;
  audio_file: string;
  recording_duration_seconds: number;
  overall_status: string;
  failed_or_unavailable_sections: string[];
  recording_alert?: RecordingAlert | null;
  processing_time_seconds: number;
  ai_synthesis_mode?: string;
  agent_execution_trace?: AgentTraceItem[];
  important_disclaimer: string;
  ui_report: UIReport;
}
