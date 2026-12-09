import os
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
N_MELS = 64
QUALITY_CLASSES = [
    "clear",
    "noisy",
    "low_volume",
    "background_interference",
]

_AUDIO_CACHE_LOCK = threading.Lock()
_AUDIO_CACHE: dict[tuple[str, int, int], tuple[np.ndarray, int]] = {}
_MAX_CACHE_ITEMS = 4

_QUALITY_MODEL_LOCK = threading.Lock()
_QUALITY_BUNDLE: dict[str, Any] | None = None

PROJECT_DIR = Path(__file__).resolve().parent
QUALITY_MODEL_PATH = PROJECT_DIR / "models" / "recording_quality_model.pth"


def _cache_key(audio_path: str) -> tuple[str, int, int] | None:
    try:
        st = os.stat(audio_path)
        return (os.path.abspath(audio_path), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def load_mono_16k(audio_path: str) -> tuple[np.ndarray, int]:
    """Load audio as 16 kHz mono float32 with a small thread-safe cache."""
    key = _cache_key(audio_path)
    if key is not None:
        with _AUDIO_CACHE_LOCK:
            cached = _AUDIO_CACHE.get(key)
            if cached is not None:
                return cached

    try:
        audio, sr = sf.read(audio_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1).astype(np.float32)
        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE).astype(
                np.float32
            )
            sr = SAMPLE_RATE
    except Exception:
        audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        audio = audio.astype(np.float32, copy=False)

    if key is not None:
        with _AUDIO_CACHE_LOCK:
            if len(_AUDIO_CACHE) >= _MAX_CACHE_ITEMS:
                oldest = next(iter(_AUDIO_CACHE))
                _AUDIO_CACHE.pop(oldest, None)
            _AUDIO_CACHE[key] = (audio, sr)

    return audio, sr


def evict_audio_cache(audio_path: str) -> None:
    """Remove a temporary audio file from the in-memory decoded cache."""
    abs_path = os.path.abspath(audio_path)
    with _AUDIO_CACHE_LOCK:
        stale_keys = [k for k in _AUDIO_CACHE if k[0] == abs_path]
        for k in stale_keys:
            _AUDIO_CACHE.pop(k, None)


def is_wav_16k_mono(file_path: str) -> bool:
    """Return True if the file is already a 16 kHz mono PCM WAV."""
    if not file_path.lower().endswith(".wav"):
        return False
    try:
        with wave.open(file_path, "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getframerate() == SAMPLE_RATE
                and wf.getsampwidth() in (2, 3, 4)
            )
    except Exception:
        return False


def _find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    winget_glob = list(
        Path.home().glob(
            "AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/**/bin/ffmpeg.exe"
        )
    )
    if winget_glob:
        return str(winget_glob[0])
    return None


def convert_to_wav_16k(input_path: str, output_wav_path: str) -> str:
    """Convert any supported audio recording to 16 kHz mono PCM WAV."""
    if is_wav_16k_mono(input_path):
        return input_path

    ffmpeg_bin = _find_ffmpeg()
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            input_path,
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-acodec",
            "pcm_s16le",
            output_wav_path,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and os.path.exists(output_wav_path):
            return output_wav_path

    # Fallback via librosa + soundfile if ffmpeg failed or is missing
    audio, _ = librosa.load(input_path, sr=SAMPLE_RATE, mono=True)
    sf.write(output_wav_path, audio, SAMPLE_RATE, subtype="PCM_16")
    return output_wav_path


def _load_quality_model() -> dict[str, Any] | None:
    global _QUALITY_BUNDLE
    with _QUALITY_MODEL_LOCK:
        if _QUALITY_BUNDLE is not None:
            return _QUALITY_BUNDLE
        if not QUALITY_MODEL_PATH.exists():
            return None

        import torch
        import torch.nn as nn

        class QualityCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(1, 16, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(16, 32, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.AdaptiveAvgPool2d((4, 4)),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(32 * 4 * 4, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 4),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.classifier(self.features(x))

        checkpoint = torch.load(
            str(QUALITY_MODEL_PATH),
            map_location="cpu",
            weights_only=True,
        )
        model = QualityCNN()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        _QUALITY_BUNDLE = {
            "model": model,
            "mean": float(checkpoint["mean"]),
            "std": float(checkpoint["std"]),
            "classes": checkpoint.get("classes", QUALITY_CLASSES),
        }
        return _QUALITY_BUNDLE


def preload_quality_model() -> bool:
    """Pre-initialize the CNN recording quality classifier."""
    return _load_quality_model() is not None


def assess_recording_quality(audio_path: str) -> dict[str, Any]:
    """Run the existing recording_quality_model.pth classifier on the audio."""
    try:
        bundle = _load_quality_model()
        if bundle is None:
            return {"status": "unavailable", "predicted_quality": "unknown"}

        import torch

        audio, _ = load_mono_16k(audio_path)
        if len(audio) == 0:
            return {"status": "error", "predicted_quality": "unknown"}

        required_length = SAMPLE_RATE * 10
        segment = audio[:required_length]
        if len(segment) < required_length:
            segment = np.pad(segment, (0, required_length - len(segment)))

        mel = librosa.feature.melspectrogram(
            y=segment,
            sr=SAMPLE_RATE,
            n_fft=1024,
            hop_length=256,
            n_mels=N_MELS,
        )
        features = np.log(mel + 1e-6).astype(np.float32)
        features = (features - bundle["mean"]) / bundle["std"]

        input_tensor = torch.tensor(features).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            outputs = bundle["model"](input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        classes = bundle["classes"]
        idx = int(torch.argmax(probabilities).item())
        scores = {
            name: round(float(probabilities[i].item()) * 100, 2)
            for i, name in enumerate(classes)
        }
        return {
            "status": "success",
            "predicted_quality": classes[idx],
            "confidence_percent": scores[classes[idx]],
            "scores": scores,
        }
    except Exception as error:
        return {
            "status": "error",
            "predicted_quality": "unknown",
            "error": str(error),
        }
