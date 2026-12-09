import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"

_CLIENT_LOCK = threading.Lock()
_GENAI_CLIENT: genai.Client | None = None
_GEMINI_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="voxora-gemini")


def get_genai_client() -> genai.Client | None:
    global _GENAI_CLIENT
    with _CLIENT_LOCK:
        if _GENAI_CLIENT is not None:
            return _GENAI_CLIENT
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return None
        _GENAI_CLIENT = genai.Client(api_key=api_key)
        return _GENAI_CLIENT


def is_api_configured() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY"))


def _build_deterministic_ui_report(
    sections: dict[str, Any],
    overall_status: str,
    recording_mode: str,
    duration: float,
    failed_sections: list[str],
    recording_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an honest, strictly measurement-backed UI report without fabricating values."""
    pitch = sections.get("pitch_analysis", {})
    vq = sections.get("voice_quality_analysis", {})
    speech = sections.get("speech_analysis", {})
    breathing = sections.get("low_energy_interval_analysis", {})
    coaching = sections.get("performance_coaching", {})
    safety = sections.get("safety_review", {})

    observations: list[str] = []
    strengths: list[str] = []
    improvements: list[str] = []

    pitch_ok = pitch.get("status") == "success"
    vq_ok = vq.get("status") == "success"
    speech_ok = speech.get("status") == "success"
    breathing_ok = breathing.get("status") == "success"

    if pitch_ok:
        avg_hz = pitch.get("average_pitch_hz")
        var_hz = pitch.get("pitch_variation_hz")
        observations.append(
            f"Your average measured pitch was {avg_hz} Hz with {var_hz} Hz variation."
        )
        if var_hz is not None:
            if var_hz >= 15:
                strengths.append("Expressive pitch variation keeps your delivery engaging.")
            else:
                improvements.append(
                    "Pitch variation was relatively narrow; gentle inflection can add emphasis."
                )

    if vq_ok:
        hnr = vq.get("hnr_db")
        observations.append(
            f"Acoustic harmonics-to-noise ratio (HNR) measured {hnr} dB."
        )
        if hnr is not None and hnr >= 12:
            strengths.append("Clear harmonic voice tone relative to background noise.")
        elif hnr is not None:
            improvements.append(
                "Lower harmonics-to-noise ratio may reflect microphone noise or vocal breathiness; try recording in a quieter room."
            )

    if speech_ok:
        wpm = speech.get("speaking_rate_wpm", 0)
        pauses = speech.get("number_of_pauses", 0)
        words = speech.get("total_words", 0)
        observations.append(
            f"Transcribed {words} words at roughly {wpm} words per minute with {pauses} detected pauses."
        )
        if 110 <= float(wpm or 0) <= 170:
            strengths.append(
                f"Comfortable speaking pace ({wpm} WPM) that is easy for listeners to follow."
            )
        elif float(wpm or 0) > 170:
            improvements.append(
                f"Speaking pace ({wpm} WPM) was brisk; short pauses at punctuation can improve clarity."
            )
        elif 0 < float(wpm or 0) < 110:
            improvements.append(
                f"Speaking pace ({wpm} WPM) was deliberate; steady phrasing can support natural flow."
            )

    if breathing_ok:
        count = breathing.get("low_energy_interval_count", 0)
        observations.append(
            f"Detected {count} low-energy/silent intervals (>= 0.25s). These are pauses in sound, not confirmed breaths."
        )

    if not observations:
        observations.append(
            "Audio was received, but clear speech or voiced acoustic features could not be reliably extracted."
        )

    if not strengths and not failed_sections:
        strengths.append("Completed a full recording session for multi-agent acoustic analysis.")

    if not improvements:
        improvements.append(
            "Continue practicing in a quiet room at a consistent microphone distance for clearest results."
        )

    mode_label = (
        "Read & Speak"
        if recording_mode == "read"
        else "Speak Freely"
        if recording_mode == "free_speech"
        else "Uploaded Recording"
        if recording_mode == "upload"
        else "Voice Recording"
    )

    if overall_status == "failed":
        summary_text = (
            f"Your {duration:.1f}-second {mode_label} recording was processed, "
            "but one or more analysis modules could not extract reliable measurements."
        )
    elif overall_status == "completed_with_limitations":
        summary_text = (
            f"Your {duration:.1f}-second {mode_label} recording has been analyzed by all six Voxora agents, "
            "with noted measurement or recording-environment limitations."
        )
    else:
        summary_text = (
            f"Your {duration:.1f}-second {mode_label} recording completed analysis across all six Voxora agents."
        )

    exercises = coaching.get("training_plan", []) if coaching.get("status") == "success" else []

    avg_wpm = float(speech.get("speaking_rate_wpm", 0) or 0) if speech_ok else 0.0
    var_hz = float(pitch.get("pitch_variation_hz", 0) or 0) if pitch_ok else 0.0
    hnr_val = float(vq.get("hnr_db", 0) or 0) if vq_ok else 0.0

    if failed_sections:
        greeting = "Good try! Speak a bit closer next time 🎙️"
    elif var_hz >= 25 and hnr_val >= 11 and 110 <= avg_wpm <= 175:
        greeting = "You sound like a singer! 🎤"
    elif 110 <= avg_wpm <= 175 and (hnr_val >= 9 or var_hz >= 15):
        greeting = "Well done! Smooth & clear voice 👏"
    elif avg_wpm > 175:
        greeting = "Great energy! Lively & expressive pace ⚡"
    elif 0 < avg_wpm < 110:
        greeting = "Calm & steady! Nice clear control 👍"
    else:
        greeting = "Great job! Natural & clear delivery ✨"

    intro = f"{duration:.0f}s {mode_label.lower()} analyzed by Voxora."

    s_good = (strengths[0].rstrip(".") + ".") if strengths else "Clear voice capture completed."
    if failed_sections:
        s_next = "Record closer to the mic in a quiet room for fuller results."
    elif improvements:
        s_next = improvements[0].rstrip(".") + "."
    else:
        s_next = "Keep your pace relaxed for wellness support."
    mike_paragraph = f"{s_good} {s_next}"

    first_exercise = exercises[0] if exercises else None
    mike_tip = (
        f"{first_exercise['name']} ({first_exercise['duration']}): {first_exercise['instructions']}"
        if first_exercise
        else "Speak at a relaxed pace in a quiet room and pause naturally at punctuation."
    )

    return {
        "mike_report": {
            "greeting": greeting,
            "intro": intro,
            "feedback_paragraph": mike_paragraph,
            "improvement_tip": mike_tip,
        },
        "overall_summary": {
            "summary": summary_text,
            "overall_status": overall_status,
            "key_observations": observations,
        },
        "pitch_analysis": {
            "available": pitch_ok,
            "average_pitch_hz": pitch.get("average_pitch_hz"),
            "minimum_pitch_hz": pitch.get("minimum_pitch_hz"),
            "maximum_pitch_hz": pitch.get("maximum_pitch_hz"),
            "pitch_range_hz": pitch.get("pitch_range_hz"),
            "pitch_variation_hz": pitch.get("pitch_variation_hz"),
            "explanation": (
                f"Your average pitch was {pitch.get('average_pitch_hz')} Hz, ranging from "
                f"{pitch.get('minimum_pitch_hz')} Hz to {pitch.get('maximum_pitch_hz')} Hz. "
                "Pitch varies naturally across individuals and speaking styles."
                if pitch_ok
                else pitch.get("error", "Pitch measurements were unavailable for this recording.")
            ),
        },
        "voice_quality": {
            "available": vq_ok,
            "jitter_local_percent": vq.get("jitter_local_percent"),
            "shimmer_local_percent": vq.get("shimmer_local_percent"),
            "hnr_db": vq.get("hnr_db"),
            "recording_quality_label": (
                recording_quality.get("predicted_quality")
                if recording_quality and recording_quality.get("status") == "success"
                else None
            ),
            "explanation": (
                f"Jitter ({vq.get('jitter_local_percent')}%) and shimmer ({vq.get('shimmer_local_percent')}%) "
                f"reflect cycle-to-cycle frequency and amplitude steadiness, while HNR ({vq.get('hnr_db')} dB) "
                "reflects tonal clarity versus noise. Microphone quality and room noise strongly influence these values."
                if vq_ok
                else vq.get("error", "Voice quality metrics were unavailable for this recording.")
            ),
        },
        "speech_analysis": {
            "available": speech_ok,
            "language": speech.get("language"),
            "total_words": speech.get("total_words"),
            "speaking_duration_seconds": speech.get("speaking_duration_seconds"),
            "speaking_rate_wpm": speech.get("speaking_rate_wpm"),
            "number_of_pauses": speech.get("number_of_pauses"),
            "total_pause_duration_seconds": speech.get("total_pause_duration_seconds"),
            "transcription": speech.get("transcription"),
            "explanation": (
                f"Detected {speech.get('total_words')} words at an estimated {speech.get('speaking_rate_wpm')} words/minute "
                f"with {speech.get('number_of_pauses')} pauses totaling {speech.get('total_pause_duration_seconds')}s."
                if speech_ok
                else speech.get("error", "Speech transcription and pacing were unavailable.")
            ),
        },
        "breathing_analysis": {
            "available": breathing_ok,
            "low_energy_interval_count": breathing.get("low_energy_interval_count"),
            "low_energy_intervals": breathing.get("low_energy_intervals", []),
            "explanation": (
                f"Found {breathing.get('low_energy_interval_count')} quiet or low-energy pauses (>= 0.25s). "
                "These reflect quiet gaps in speech, not confirmed breathing events or respiratory rate."
                if breathing_ok
                else breathing.get("error", "Low-energy interval detection was unavailable.")
            ),
            "limitations": breathing.get(
                "important_note",
                "Low-energy intervals are not confirmed breathing events. Respiratory rate cannot be calculated.",
            ),
        },
        "voice_strengths": strengths,
        "areas_to_improve": improvements,
        "personalized_feedback": {
            "available": coaching.get("status") == "success",
            "exercises": exercises,
            "suggestions": [
                "Practice speaking at a steady, relaxed pace in a quiet room.",
                "Stay hydrated and avoid straining or shouting during practice.",
            ],
            "reminder": coaching.get(
                "reminder",
                "These are general voice coaching exercises, not medical treatment.",
            ),
        },
        "safety_and_reliability": {
            "warnings": safety.get("warnings", []),
            "passed_checks": safety.get("passed_checks", []),
            "recommendations": safety.get("recommendations", []),
            "unavailable_sections": failed_sections,
            "medical_diagnosis": False,
            "final_note": safety.get(
                "final_note",
                "VocalHealth AI provides technical acoustic observations and wellness support, not a medical diagnosis.",
            ),
        },
    }


def synthesize_user_report(
    report: dict[str, Any],
    timeout_seconds: float = 2.5,
) -> tuple[dict[str, Any], str]:
    """
    Use Gemini 3.5 Flash Lite (matching the ADK agents' configured model) to generate
    clear, ordinary-user explanations strictly grounded in the specialist tool results.
    Falls back to deterministic formatting if the API is unavailable or slow.
    """
    sections = report.get("sections", {})
    overall_status = report.get("overall_status", "unknown")
    recording_mode = report.get("recording_mode", "unspecified")
    duration = float(report.get("recording_duration_seconds", 0))
    failed_sections = report.get("failed_or_unavailable_sections", [])
    recording_quality = report.get("recording_quality")

    base_ui = _build_deterministic_ui_report(
        sections=sections,
        overall_status=overall_status,
        recording_mode=recording_mode,
        duration=duration,
        failed_sections=failed_sections,
        recording_quality=recording_quality,
    )

    recording_alert = report.get("recording_alert")
    if isinstance(recording_alert, dict) and recording_alert.get("type") == "too_noisy":
        base_ui["mike_report"]["greeting"] = "Too noisy — let's record another session 🎙️"
        base_ui["mike_report"]["intro"] = "Background noise was too high for reliable analysis."
        base_ui["mike_report"]["feedback_paragraph"] = (
            "Too much background noise masked your voice clarity. Please move to a quieter room and record another session."
        )
        base_ui["mike_report"]["improvement_tip"] = (
            "Find a quiet indoor spot and hold the microphone steady about 6–8 inches away."
        )
        return base_ui, "alert_too_noisy"

    if isinstance(recording_alert, dict) and recording_alert.get("type") == "pitch_out_of_range":
        base_ui["mike_report"]["greeting"] = recording_alert.get(
            "title", "We're sorry — you need to meet a doctor 😔"
        )
        base_ui["mike_report"]["intro"] = (
            f"Average pitch ({base_ui['pitch_analysis'].get('average_pitch_hz')} Hz) is outside the 85–255 Hz optimal range."
        )
        base_ui["mike_report"]["feedback_paragraph"] = (
            "We're sorry — your voice pitch is outside the optimal range, so you need to meet a doctor. "
            "Rest your voice and share these readings during your visit."
        )
        base_ui["mike_report"]["improvement_tip"] = recording_alert.get(
            "feedback",
            "Rest your voice, stay hydrated, avoid straining, and consult a doctor for clinical evaluation.",
        )

    client = get_genai_client()
    if client is None:
        return base_ui, "fallback_no_api_key"

    pitch_sec = sections.get("pitch_analysis", {})
    vq_sec = sections.get("voice_quality_analysis", {})
    speech_sec = sections.get("speech_analysis", {})
    breath_sec = sections.get("low_energy_interval_analysis", {})
    coach_sec = sections.get("performance_coaching", {})
    safety_sec = sections.get("safety_review", {})

    prompt_payload = {
        "mode": recording_mode,
        "duration_s": duration,
        "status": overall_status,
        "quality": (recording_quality or {}).get("predicted_quality"),
        "pitch": {
            "status": pitch_sec.get("status"),
            "avg_hz": pitch_sec.get("average_pitch_hz"),
            "min_hz": pitch_sec.get("minimum_pitch_hz"),
            "max_hz": pitch_sec.get("maximum_pitch_hz"),
            "var_hz": pitch_sec.get("pitch_variation_hz"),
        },
        "voice_quality": {
            "status": vq_sec.get("status"),
            "jitter_pct": vq_sec.get("jitter_local_percent"),
            "shimmer_pct": vq_sec.get("shimmer_local_percent"),
            "hnr_db": vq_sec.get("hnr_db"),
        },
        "speech": {
            "status": speech_sec.get("status"),
            "words": speech_sec.get("total_words"),
            "wpm": speech_sec.get("speaking_rate_wpm"),
            "pauses": speech_sec.get("number_of_pauses"),
            "pause_s": speech_sec.get("total_pause_duration_seconds"),
        },
        "low_energy": {
            "status": breath_sec.get("status"),
            "count": breath_sec.get("low_energy_interval_count"),
        },
        "exercises": [ex.get("name") for ex in coach_sec.get("training_plan", [])],
        "warnings_count": len(safety_sec.get("warnings", [])),
        "failed": failed_sections,
    }

    system_instruction = (
        "You are Mike, Voxora's friendly voice coordinator summarizing six specialist agents. "
        "Rules: use ONLY provided numbers; never invent values; never diagnose disease or label healthy/unhealthy; "
        "never call low-energy intervals confirmed breaths. "
        "Return JSON keys: mike_greeting (<= 7 words praising how they spoke with 1 emoji, e.g. 'You sound like a singer! 🎤' or 'Well done! Smooth & clear 👏'), "
        "mike_intro (1 very short phrase <= 8 words), "
        "mike_feedback (STRICTLY 2 short sentences, <= 22 words total, fitting in 2 lines: 1 strength + 1 improvement/note), "
        "mike_tip (1 practical actionable tip sentence), "
        "overall_summary_text (str), key_observations (2-3 short strs), "
        "pitch_explanation (str), voice_quality_explanation (str), speech_explanation (str), "
        "breathing_explanation (str), voice_strengths (1-3 short strs), areas_to_improve (1-3 short strs), "
        "coaching_suggestions (2 short strs)."
    )

    def _call_gemini() -> str:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=json.dumps(prompt_payload, separators=(",", ":"), ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=0.2,
                max_output_tokens=600,
                http_options=types.HttpOptions(timeout=10000),
            ),
        )
        return (response.text or "").strip()

    try:
        future = _GEMINI_EXECUTOR.submit(_call_gemini)
        raw_text = future.result(timeout=timeout_seconds)
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            return base_ui, "fallback_invalid_json"

        if not (isinstance(recording_alert, dict) and recording_alert.get("type") == "pitch_out_of_range"):
            if isinstance(parsed.get("mike_greeting"), str) and parsed["mike_greeting"].strip():
                base_ui["mike_report"]["greeting"] = parsed["mike_greeting"].strip()
            if isinstance(parsed.get("mike_intro"), str) and parsed["mike_intro"].strip():
                base_ui["mike_report"]["intro"] = parsed["mike_intro"].strip()
            if isinstance(parsed.get("mike_feedback"), str) and parsed["mike_feedback"].strip():
                base_ui["mike_report"]["feedback_paragraph"] = parsed["mike_feedback"].strip()
            if isinstance(parsed.get("mike_tip"), str) and parsed["mike_tip"].strip():
                base_ui["mike_report"]["improvement_tip"] = parsed["mike_tip"].strip()

        if isinstance(parsed.get("overall_summary_text"), str) and parsed["overall_summary_text"].strip():
            base_ui["overall_summary"]["summary"] = parsed["overall_summary_text"].strip()
        if isinstance(parsed.get("key_observations"), list) and parsed["key_observations"]:
            base_ui["overall_summary"]["key_observations"] = [
                str(item) for item in parsed["key_observations"][:4]
            ]
        if base_ui["pitch_analysis"]["available"] and isinstance(parsed.get("pitch_explanation"), str):
            base_ui["pitch_analysis"]["explanation"] = parsed["pitch_explanation"].strip()
        if base_ui["voice_quality"]["available"] and isinstance(parsed.get("voice_quality_explanation"), str):
            base_ui["voice_quality"]["explanation"] = parsed["voice_quality_explanation"].strip()
        if base_ui["speech_analysis"]["available"] and isinstance(parsed.get("speech_explanation"), str):
            base_ui["speech_analysis"]["explanation"] = parsed["speech_explanation"].strip()
        if base_ui["breathing_analysis"]["available"] and isinstance(parsed.get("breathing_explanation"), str):
            base_ui["breathing_analysis"]["explanation"] = parsed["breathing_explanation"].strip()
        if isinstance(parsed.get("voice_strengths"), list) and parsed["voice_strengths"]:
            base_ui["voice_strengths"] = [str(item) for item in parsed["voice_strengths"][:4]]
        if isinstance(parsed.get("areas_to_improve"), list) and parsed["areas_to_improve"]:
            base_ui["areas_to_improve"] = [str(item) for item in parsed["areas_to_improve"][:4]]
        if isinstance(parsed.get("coaching_suggestions"), list) and parsed["coaching_suggestions"]:
            base_ui["personalized_feedback"]["suggestions"] = [
                str(item) for item in parsed["coaching_suggestions"][:4]
            ]

        return base_ui, "gemini_3_5_flash_lite"
    except FuturesTimeoutError:
        return base_ui, "fallback_fast_timeout"
    except Exception:
        return base_ui, "fallback_runtime"
