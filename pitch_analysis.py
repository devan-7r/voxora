
import numpy as np
import librosa

SAMPLE_RATE = 16000
audio_path = "audio/test_voice.wav"

print("Starting VocalHealth pitch analysis...")

audio, sr = librosa.load(
    audio_path,
    sr=SAMPLE_RATE,
    mono=True
)

print("Voice recording loaded!")
print("Duration:", round(len(audio) / sr, 2), "seconds")

pitch = librosa.yin(
    audio,
    fmin=65,
    fmax=400,
    sr=sr,
    frame_length=2048,
    hop_length=256
)

rms = librosa.feature.rms(
    y=audio,
    frame_length=2048,
    hop_length=256
)[0]

# Match the number of frames
min_length = min(len(pitch), len(rms))
pitch = pitch[:min_length]
rms = rms[:min_length]

threshold = max(0.003, np.max(rms) * 0.05)
valid_pitch = pitch[rms > threshold]

if len(valid_pitch) == 0:
    print("No reliable voiced frames detected.")
else:
    print("\n========== VOCALHEALTH PITCH ANALYSIS ==========")
    print(f"Average pitch: {np.mean(valid_pitch):.2f} Hz")
    print(f"Minimum pitch: {np.min(valid_pitch):.2f} Hz")
    print(f"Maximum pitch: {np.max(valid_pitch):.2f} Hz")
    print(f"Pitch range: {np.ptp(valid_pitch):.2f} Hz")
    print(f"Pitch variation: {np.std(valid_pitch):.2f} Hz")
    print("================================================")

print("Pitch analysis completed!")
