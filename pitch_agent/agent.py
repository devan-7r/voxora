
import librosa
import numpy as np

from google.adk.agents import Agent
from audio_utils import load_mono_16k


# TOOL: Actual pitch measurement
def analyze_pitch(audio_path: str) -> dict:
    """
    Measures average, minimum, maximum and variation
    of pitch from a voice recording.

    Args:
        audio_path: Path to the voice recording.

    Returns:
        A dictionary containing measured pitch values.
    """

    try:
        audio, sr = load_mono_16k(audio_path)

        if len(audio) == 0:
            return {"error": "Audio recording is empty."}

        pitch = librosa.yin(
            audio,
            fmin=65,
            fmax=400,
            sr=sr,
            frame_length=2048,
            hop_length=512
        )

        rms = librosa.feature.rms(
            y=audio,
            frame_length=2048,
            hop_length=512
        )[0]

        # Match frame counts
        count = min(len(pitch), len(rms))
        pitch = pitch[:count]
        rms = rms[:count]

        threshold = max(0.003, np.max(rms) * 0.05)
        valid_pitch = pitch[rms > threshold]

        if len(valid_pitch) == 0:
            return {
                "error": "No reliable voiced frames detected."
            }

        return {
            "status": "success",
            "duration_seconds": round(len(audio) / sr, 2),
            "average_pitch_hz": round(float(np.mean(valid_pitch)), 2),
            "minimum_pitch_hz": round(float(np.min(valid_pitch)), 2),
            "maximum_pitch_hz": round(float(np.max(valid_pitch)), 2),
            "pitch_range_hz": round(float(np.ptp(valid_pitch)), 2),
            "pitch_variation_hz": round(float(np.std(valid_pitch)), 2)
        }

    except Exception as error:
        return {"error": str(error)}


# ACTUAL AI AGENT
root_agent = Agent(
    name="pitch_analyst",
    model="gemini-3.5-flash-lite",

    description=(
        "Specialist agent that analyses acoustic pitch "
        "measurements from human voice recordings."
    ),

    instruction="""
    You are VocalHealth AI's Pitch Analyst.

    Your responsibilities:

    1. Use the analyze_pitch tool to measure the recording.
    2. Explain average pitch, minimum pitch and maximum pitch.
    3. Explain pitch range and pitch variation.
    4. Identify missing or unreliable measurements.
    5. Provide simple voice-related observations.

    IMPORTANT RULES:

    - Never invent numerical measurements.
    - Use only values returned by the analysis tool.
    - Do not diagnose medical conditions.
    - Do not label a voice healthy or unhealthy based
      only on pitch.
    - Explain that pitch varies naturally between people.
    - If the tool returns an error, explain it clearly.

    Present the results in a beginner-friendly format.
    """,

    tools=[analyze_pitch]
)
