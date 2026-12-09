
import librosa
import parselmouth
from parselmouth.praat import call
import numpy as np

# Step 1: Load voice recording
audio_path = "audio/test_voice.wav"

audio, sr = librosa.load(
    audio_path,
    sr=16000,
    mono=True
)

print("Voice recording loaded!")
print("Duration:", round(len(audio) / sr, 2), "seconds")

# Step 2: Convert audio into Praat Sound
sound = parselmouth.Sound(
    audio,
    sampling_frequency=sr
)

# Step 3: Create Point Process
point_process = call(
    sound,
    "To PointProcess (periodic, cc)",
    65,
    400
)

# Step 4: Calculate Jitter
jitter = call(
    point_process,
    "Get jitter (local)",
    0,
    0,
    0.0001,
    0.02,
    1.3
)

# Step 5: Calculate Shimmer
shimmer = call(
    [sound, point_process],
    "Get shimmer (local)",
    0,
    0,
    0.0001,
    0.02,
    1.3,
    1.6
)

# Step 6: Calculate Harmonics-to-Noise Ratio
harmonicity = call(
    sound,
    "To Harmonicity (cc)",
    0.01,
    65,
    0.1,
    1.0
)

hnr = call(
    harmonicity,
    "Get mean",
    0,
    0
)

# Step 7: Display results
print("\n========== VOCALHEALTH VOICE QUALITY ==========")

print(f"Jitter: {jitter:.6f}")
print(f"Shimmer: {shimmer:.6f}")
print(f"HNR: {hnr:.2f} dB")

print("================================================")
print("Voice quality analysis completed!")
