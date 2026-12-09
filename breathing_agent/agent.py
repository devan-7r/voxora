
import os
import librosa
import numpy as np

from google.adk.agents import Agent
from audio_utils import load_mono_16k


def analyze_breathing(audio_path: str) -> dict:
    """
    Detects low-energy intervals.
    These intervals are NOT confirmed breathing events.
    """

    try:
        if not os.path.exists(audio_path):
            return {"error": f"Audio file not found: {audio_path}"}

        audio, sr = load_mono_16k(audio_path)

        if len(audio) == 0:
            return {"error": "Audio recording is empty."}

        frame_length = 512
        hop_length = 256

        rms = librosa.feature.rms(
            y=audio,
            frame_length=frame_length,
            hop_length=hop_length
        )[0]

        threshold = max(0.003, float(np.max(rms)) * 0.05)

        low_energy = rms < threshold

        intervals = []
        start = None

        for i, value in enumerate(low_energy):

            timestamp = i * hop_length / sr

            if value and start is None:
                start = timestamp

            elif not value and start is not None:
                end = timestamp

                if end - start >= 0.25:
                    intervals.append({
                        "start_seconds": round(start, 2),
                        "end_seconds": round(end, 2),
                        "duration_seconds": round(end - start, 2)
                    })

                start = None

        if start is not None:
            end = len(audio) / sr

            if end - start >= 0.25:
                intervals.append({
                    "start_seconds": round(start, 2),
                    "end_seconds": round(end, 2),
                    "duration_seconds": round(end - start, 2)
                })

        return {
            "status": "success",
            "recording_duration_seconds": round(len(audio) / sr, 2),
            "low_energy_interval_count": len(intervals),
            "low_energy_intervals": intervals,
            "important_note": (
                "These are silent or low-energy intervals, "
                "not confirmed breathing events. "
                "Respiratory rate cannot be calculated from this analysis."
            )
        }

    except Exception as error:
        return {"error": str(error)}


root_agent = Agent(
    name="breathing_analyst",
    model="gemini-3.5-flash-lite",
    description="Examines low-energy intervals in voice recordings.",
    instruction="""
    You are VocalHealth AI's Breathing Analyst.

    1. Use analyze_breathing to inspect the recording.
    2. Explain detected low-energy intervals.
    3. Never call silence a breathing event.
    4. Never calculate or invent respiratory rate from silence.
    5. Explain that microphone quality and background noise affect results.
    6. Never diagnose respiratory or other medical conditions.
    7. Clearly explain the limitations of this prototype.

    Present results in simple language.
    """,
    tools=[analyze_breathing]
)
