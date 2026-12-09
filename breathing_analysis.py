
import librosa
import numpy as np

# Step 1: Load recording
audio_path = "audio/test_voice.wav"

audio, sr = librosa.load(
    audio_path,
    sr=16000,
    mono=True
)

print("Recording loaded!")
print("Duration:", round(len(audio) / sr, 2), "seconds")

# Step 2: Divide audio into short frames
frame_length = 1024
hop_length = 256

rms = librosa.feature.rms(
    y=audio,
    frame_length=frame_length,
    hop_length=hop_length
)[0]

times = librosa.frames_to_time(
    np.arange(len(rms)),
    sr=sr,
    hop_length=hop_length
)

# Step 3: Calculate energy threshold
threshold = max(0.003, np.max(rms) * 0.05)

# Step 4: Detect low-energy regions
low_energy = rms < threshold

# Step 5: Find continuous low-energy intervals
intervals = []
start = None

for i, is_low in enumerate(low_energy):

    if is_low and start is None:
        start = times[i]

    elif not is_low and start is not None:
        end = times[i]

        if end - start >= 0.25:
            intervals.append((start, end))

        start = None

if start is not None:
    end = times[-1]

    if end - start >= 0.25:
        intervals.append((start, end))

# Step 6: Display results
print("\n========== VOCALHEALTH BREATHING ANALYSIS ==========")

print("Low-energy intervals detected:", len(intervals))

if len(intervals) == 0:
    print("No suitable intervals detected.")
    print("Breathing analysis unavailable.")
else:
    print("\nDetected low-energy intervals:")

    for index, (start, end) in enumerate(intervals, 1):
        print(
            f"Interval {index}: "
            f"{start:.2f}s - {end:.2f}s "
            f"({end-start:.2f}s)"
        )

    print("\nNote: These are silent/low-energy intervals,")
    print("NOT confirmed breathing events.")

print("\n=====================================================")
print("Breathing analysis completed!")
