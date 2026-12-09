
import os
import threading
from google.adk.agents import Agent
from faster_whisper import WhisperModel
from audio_utils import load_mono_16k

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: WhisperModel | None = None


def get_whisper_model() -> WhisperModel:
    global _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_MODEL is None:
            _WHISPER_MODEL = WhisperModel(
                "tiny",
                device="cpu",
                compute_type="int8",
                cpu_threads=2,
            )
        return _WHISPER_MODEL


def preload_whisper_model() -> bool:
    """Pre-initialize WhisperModel at server startup for low-latency analysis."""
    get_whisper_model()
    return True


def analyze_speech(audio_path: str, language: str | None = None) -> dict:
    """
    Analyses transcription, speaking speed and pauses.
    """

    try:
        if not os.path.exists(audio_path):
            return {"error": f"Audio file not found: {audio_path}"}

        model = get_whisper_model()
        audio, _ = load_mono_16k(audio_path)

        transcribe_kwargs: dict = {
            "word_timestamps": True,
            "beam_size": 1,
            "condition_on_previous_text": False,
        }
        if language and language.strip():
            transcribe_kwargs["language"] = language.strip().lower()

        segments, info = model.transcribe(audio, **transcribe_kwargs)

        words = []
        pauses = []
        speech_duration = 0
        previous_end = None

        for segment in segments:
            speech_duration += segment.end - segment.start

            for word in segment.words or []:
                words.append(word.word)

                if previous_end is not None:
                    gap = word.start - previous_end

                    if gap > 0.25:
                        pauses.append(round(gap, 2))

                previous_end = word.end

        total_words = len(words)

        speaking_rate = (
            total_words / (speech_duration / 60)
            if speech_duration > 0 else 0
        )

        return {
            "status": "success",
            "language": info.language,
            "total_words": total_words,
            "speaking_duration_seconds": round(speech_duration, 2),
            "speaking_rate_wpm": round(speaking_rate, 2),
            "number_of_pauses": len(pauses),
            "total_pause_duration_seconds": round(sum(pauses), 2),
            "transcription": " ".join(words),
            "note": "Speech timing and pause detection are approximate."
        }

    except Exception as error:
        return {"error": str(error)}


root_agent = Agent(
    name="speech_analyst",
    model="gemini-3.5-flash-lite",
    description="Analyses speech transcription, speaking speed and pauses.",
    instruction="""
    You are VocalHealth AI's Speech Analyst.

    1. Use analyze_speech to analyse the audio.
    2. Explain speaking rate in words per minute.
    3. Explain pauses and transcription in simple language.
    4. Report only measurements returned by the tool.
    5. Never invent numerical values.
    6. Never diagnose medical conditions.
    7. Do not label someone as healthy or unhealthy.
    8. Explain that speaking speed varies naturally between people.
    9. Mention that speech recognition and pause detection can contain errors.

    Present the results in a beginner-friendly format.
    """,
    tools=[analyze_speech]
)
