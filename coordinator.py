import json
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from audio_utils import assess_recording_quality, load_mono_16k
from ai_synthesizer import synthesize_user_report
from pitch_agent.agent import analyze_pitch
from voice_quality_agent.agent import analyze_voice_quality
from speech_agent.agent import analyze_speech
from breathing_agent.agent import analyze_breathing
from performance_coach_agent.agent import create_voice_training_plan
from safety_reviewer_agent.agent import review_analysis
from coordinator_agent.agent import (
    generate_vocalhealth_report,
    root_agent as coordinator_root_agent,
)


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "results"
SESSIONS_DIR = OUTPUT_DIR / "sessions"

_EXECUTOR = ThreadPoolExecutor(max_workers=5, thread_name_prefix="vh-agent")


def run_analysis(function, audio_path, agent_name):
    """Run one specialist without crashing the entire report."""
    started = time.perf_counter()
    try:
        result = function(str(audio_path))

        if not isinstance(result, dict):
            raise TypeError("Specialist did not return a dictionary.")

        if "status" not in result and "error" in result:
            result = {**result, "status": "error"}

        return result, round(time.perf_counter() - started, 3)

    except Exception as error:
        print(f"[ERROR] {agent_name}: {error}")

        return {
            "status": "error",
            "error": str(error),
        }, round(time.perf_counter() - started, 3)


def get_status(result):
    return result.get("status", "unknown")


def make_json_safe(value):
    """Convert NumPy values, NaN/Inf floats, and nested results into JSON-safe values."""
    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    return value


def _map_quality_status(quality_result: dict[str, Any]) -> str:
    if quality_result.get("status") != "success":
        return "unknown"
    predicted = str(quality_result.get("predicted_quality", "unknown")).lower()
    if predicted == "clear":
        return "clear"
    if predicted == "noisy":
        return "noisy"
    if predicted in ("background_interference", "low_volume"):
        return "unclear"
    return "unknown"


def generate_report(
    audio_path,
    recording_mode: str = "unspecified",
    session_id: str | None = None,
    session_metadata: dict[str, Any] | None = None,
    include_ai_summary: bool = True,
    output_file: Path | None = None,
):
    total_start = time.perf_counter()
    audio_path = Path(audio_path)

    if not audio_path.is_absolute():
        audio_path = PROJECT_DIR / audio_path

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    session_id = session_id or str(uuid.uuid4())

    print("\n================================")
    print(" VOCALHEALTH AI - ANALYSIS START")
    print("================================\n")

    # Pre-decode audio once so concurrent acoustic analysts share the buffer.
    load_mono_16k(str(audio_path))

    # 1. Run the four audio-analysis specialists + recording quality CNN concurrently.
    print("[1-4/6] Running Pitch, Voice Quality, Speech, and Breathing Analysts in parallel...")
    language_hint = (session_metadata or {}).get("language")
    pitch_future = _EXECUTOR.submit(run_analysis, analyze_pitch, audio_path, "Pitch Analyst")
    vq_future = _EXECUTOR.submit(
        run_analysis, analyze_voice_quality, audio_path, "Voice Quality Analyst"
    )
    speech_future = _EXECUTOR.submit(
        run_analysis,
        lambda p: analyze_speech(p, language=language_hint),
        audio_path,
        "Speech Analyst",
    )
    breathing_future = _EXECUTOR.submit(
        run_analysis, analyze_breathing, audio_path, "Breathing Analyst"
    )
    quality_future = _EXECUTOR.submit(
        run_analysis, assess_recording_quality, audio_path, "Recording Quality CNN"
    )

    pitch, pitch_sec = pitch_future.result()
    voice_quality, vq_sec = vq_future.result()
    speech, speech_sec = speech_future.result()
    breathing, breathing_sec = breathing_future.result()
    recording_quality, _ = quality_future.result()

    # 2. Generate coaching from actual speech results.
    print("[5/6] Running Performance Coach...")
    coach_start = time.perf_counter()
    if get_status(speech) == "success":
        coaching = create_voice_training_plan(
            speaking_rate_wpm=float(speech.get("speaking_rate_wpm", 0)),
            pause_count=int(speech.get("number_of_pauses", 0)),
            voice_goal="clear and confident speaking",
        )
    else:
        coaching = {
            "status": "unavailable",
            "reason": "Speech analysis did not complete successfully.",
        }
    coach_sec = round(time.perf_counter() - coach_start, 3)

    # 3. Determine recording duration from actual results.
    duration = (
        pitch.get("duration_seconds")
        or voice_quality.get("duration_seconds")
        or breathing.get("recording_duration_seconds")
        or 0
    )
    duration = float(duration)

    pitch_status = get_status(pitch)
    pitch_boundary_warning = (
        pitch_status == "success"
        and float(pitch.get("maximum_pitch_hz", 0) or 0) >= 400.0
    )
    if pitch_boundary_warning:
        pitch_status = "unreliable"

    # 4. Detect recording alerts: too noisy OR pitch significantly outside optimal 85-255 Hz range.
    predicted_quality = str(recording_quality.get("predicted_quality", "unknown")).lower()
    quality_conf = float(recording_quality.get("confidence_percent", 0) or 0)
    hnr_val = voice_quality.get("hnr_db")
    avg_pitch_val = pitch.get("average_pitch_hz")

    is_too_noisy = False
    if recording_quality.get("status") == "success":
        if predicted_quality in ("noisy", "background_interference") and quality_conf >= 55.0:
            is_too_noisy = True
        elif predicted_quality in ("noisy", "background_interference") and get_status(pitch) != "success":
            is_too_noisy = True
    if hnr_val is not None and float(hnr_val) < 3.5:
        is_too_noisy = True
    if (
        hnr_val is not None
        and float(hnr_val) < 5.0
        and voice_quality.get("jitter_local_percent") is None
        and int(speech.get("total_words", 0) or 0) == 0
    ):
        is_too_noisy = True

    pitch_out_of_range_dir: str | None = None
    if not is_too_noisy and get_status(pitch) == "success" and avg_pitch_val is not None:
        avg_hz = float(avg_pitch_val)
        if avg_hz < 80.0:
            pitch_out_of_range_dir = "low"
        elif avg_hz > 270.0:
            pitch_out_of_range_dir = "high"

    # 5. Run the Safety Reviewer.
    print("[6/6] Running Safety Reviewer...")
    safety_start = time.perf_counter()
    safety = review_analysis(
        recording_duration=duration,
        quality_status=_map_quality_status(recording_quality),
        pitch_status=pitch_status,
        voice_quality_status=get_status(voice_quality),
        speech_status=get_status(speech),
        breathing_status=(
            "low_energy_only"
            if get_status(breathing) == "success"
            else get_status(breathing)
        ),
        reported_health_claims=(
            "pitch_outside_optimal_range" if pitch_out_of_range_dir else "none"
        ),
    )
    safety_sec = round(time.perf_counter() - safety_start, 3)

    additional_warnings = []
    if is_too_noisy:
        additional_warnings.append(
            "Audio is too noisy for reliable analysis. Please record another session in a quieter space."
        )
    if pitch_out_of_range_dir:
        additional_warnings.append(
            f"Average measured pitch ({float(avg_pitch_val):.1f} Hz) is outside the typical 85-255 Hz speaking range. "
            "Acoustic screening is not a medical diagnosis; please consult a doctor for a clinical evaluation."
        )
    if (session_metadata or {}).get("trimmed_from_longer"):
        additional_warnings.append(
            "Uploaded audio exceeded 60 seconds; analysis reflects the first 60 seconds."
        )
    if duration < 30:
        additional_warnings.append(
            "Recording is shorter than the 30-second target. "
            "Measurements may be less representative than a full 30-second sample."
        )
    if pitch_boundary_warning:
        additional_warnings.append(
            "Maximum pitch reached the configured 400 Hz analysis ceiling. "
            "The actual maximum may be higher; review the pitch range before interpreting it."
        )
    if recording_quality.get("status") == "success" and recording_quality.get("predicted_quality") in (
        "low_volume",
        "background_interference",
    ):
        additional_warnings.append(
            f"Recording quality classifier flagged '{recording_quality.get('predicted_quality')}'."
        )

    safety["warnings"].extend(additional_warnings)

    # 5. Build the final report using the existing coordinator agent tool.
    specialist_results = {
        "pitch_analysis": pitch,
        "voice_quality_analysis": voice_quality,
        "speech_analysis": speech,
        "low_energy_interval_analysis": breathing,
        "performance_coaching": coaching,
        "safety_review": safety,
    }

    coordinator_bundle = generate_vocalhealth_report(
        pitch_results=json.dumps(make_json_safe(pitch)),
        voice_quality_results=json.dumps(make_json_safe(voice_quality)),
        speech_results=json.dumps(make_json_safe(speech)),
        breathing_results=json.dumps(make_json_safe(breathing)),
        coaching_results=json.dumps(make_json_safe(coaching)),
        safety_results=json.dumps(make_json_safe(safety)),
    )

    failed_agents = [
        name
        for name, result in specialist_results.items()
        if result.get("status") in ["error", "unavailable"]
    ]

    overall_status = (
        "failed"
        if failed_agents
        else "completed_with_limitations"
        if safety.get("warnings")
        else "success"
    )

    recording_alert: dict[str, Any] | None = None
    if is_too_noisy:
        recording_alert = {
            "type": "too_noisy",
            "title": "Too noisy, let's record another session.",
            "message": "Background noise is interfering with your voice clarity. Move to a quieter spot and record again.",
        }
    elif pitch_out_of_range_dir:
        direction_word = "higher" if pitch_out_of_range_dir == "high" else "lower"
        avg_hz_rounded = round(float(avg_pitch_val), 1)
        recording_alert = {
            "type": "pitch_out_of_range",
            "direction": pitch_out_of_range_dir,
            "title": "We're sorry — you need to meet a doctor 😔",
            "message": (
                f"We're sorry to share that your average voice pitch ({avg_hz_rounded} Hz) is noticeably "
                f"{direction_word} than the optimal speaking range (85–255 Hz). Please rest your voice, "
                "stay hydrated, and meet a doctor or ENT specialist for a proper clinical checkup."
            ),
            "feedback": (
                "Avoid straining, shouting, or whispering while your voice feels unusual, and share these acoustic readings with your doctor."
            ),
        }

    report = {
        "session_id": session_id,
        "report_title": coordinator_bundle.get(
            "report_title", "Voxora - Voice Analysis Report"
        ),
        "coordinator_agent": coordinator_root_agent.name,
        "recording_mode": recording_mode,
        "session_metadata": session_metadata or {},
        "audio_file": audio_path.name,
        "recording_duration_seconds": round(duration, 2),
        "overall_status": overall_status,
        "failed_or_unavailable_sections": failed_agents,
        "recording_quality": recording_quality,
        "recording_alert": recording_alert,
        "sections": specialist_results,
        "agent_execution_trace": [
            {"agent": "pitch_analyst", "status": get_status(pitch), "duration_seconds": pitch_sec},
            {"agent": "voice_quality_analyst", "status": get_status(voice_quality), "duration_seconds": vq_sec},
            {"agent": "speech_analyst", "status": get_status(speech), "duration_seconds": speech_sec},
            {"agent": "breathing_analyst", "status": get_status(breathing), "duration_seconds": breathing_sec},
            {"agent": "performance_coach", "status": get_status(coaching), "duration_seconds": coach_sec},
            {"agent": "safety_reviewer", "status": "success", "duration_seconds": safety_sec},
            {"agent": coordinator_root_agent.name, "status": "success"},
        ],
        "important_disclaimer": (
            "This report describes technical acoustic and speech observations "
            "and general speaking exercises. It is not a medical diagnosis and "
            "cannot confirm or rule out any disease. Low-energy intervals are "
            "not confirmed breathing events. Recording quality and measurement "
            "limitations must be considered."
        ),
    }

    if include_ai_summary:
        ui_report, synthesis_mode = synthesize_user_report(report)
        report["ui_report"] = ui_report
        report["ai_synthesis_mode"] = synthesis_mode

    report["processing_time_seconds"] = round(time.perf_counter() - total_start, 3)

    # 6. Save JSON report (both canonical results/vocalhealth_report.json and per-session file).
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    target_file = output_file or (OUTPUT_DIR / "vocalhealth_report.json")
    safe_report = make_json_safe(report)

    with open(target_file, "w", encoding="utf-8") as file:
        json.dump(safe_report, file, indent=4, ensure_ascii=False)

    session_file = SESSIONS_DIR / f"{session_id}.json"
    with open(session_file, "w", encoding="utf-8") as file:
        json.dump(safe_report, file, indent=4, ensure_ascii=False)

    print("\n================================")
    print(" VOCALHEALTH REPORT GENERATED")
    print("================================")
    print(f"Recording: {audio_path.name}")
    print(f"Duration: {duration} seconds")
    print(f"Overall status: {report['overall_status']}")
    print(f"Processing time: {report['processing_time_seconds']}s")
    print(f"Saved to: {target_file}")

    return safe_report


if __name__ == "__main__":
    test_audio = PROJECT_DIR / "audio" / "test_voice.wav"
    final_report = generate_report(test_audio)
