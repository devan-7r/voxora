
import os
import csv
import numpy as np
import soundfile as sf

SOURCE = "dataset/source_clear"
OUTPUT = "dataset"

# Create output folders
folders = {
    "noisy": "source_noisy",
    "low_volume": "source_low_volume",
    "background_interference": "source_interference"
}

for folder in folders.values():
    os.makedirs(os.path.join(OUTPUT, folder), exist_ok=True)

rng = np.random.default_rng(42)

records = []

for filename in os.listdir(SOURCE):

    if not filename.endswith(".wav"):
        continue

    filepath = os.path.join(SOURCE, filename)

    audio, sr = sf.read(filepath, dtype="float32")

    # Ensure mono audio
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # 1. Add white noise
    signal_power = np.mean(audio ** 2)

    if signal_power > 0:
        noise = rng.normal(0, 1, len(audio)).astype(np.float32)
        noise_power = np.mean(noise ** 2)

        # Approximately 10 dB signal-to-noise ratio
        noise = noise * np.sqrt(signal_power / (10 * noise_power))

        noisy_audio = audio + noise
    else:
        noisy_audio = audio.copy()

    noisy_audio = np.clip(noisy_audio, -1, 1)

    # 2. Reduce volume
    low_audio = audio * 0.15

    # 3. Add simulated electrical hum and background noise
    time = np.arange(len(audio)) / sr

    hum = 0.025 * np.sin(2 * np.pi * 50 * time)

    background = rng.normal(
        0, 0.008, len(audio)
    ).astype(np.float32)

    interference_audio = audio + hum + background

    interference_audio = np.clip(
        interference_audio, -1, 1
    )

    # Save generated recordings
    variations = {
        "noisy": noisy_audio,
        "low_volume": low_audio,
        "background_interference": interference_audio
    }

    for label, waveform in variations.items():

        output_folder = folders[label]

        output_name = filename.replace(
            "clear_", f"{label}_"
        )

        output_path = os.path.join(
            OUTPUT, output_folder, output_name
        )

        sf.write(output_path, waveform, sr)

        records.append({
            "filename": output_name,
            "folder": output_folder,
            "original_file": filename,
            "sample_rate": sr,
            "label": label
        })

    print("Processed:", filename)

# Save augmentation metadata separately
metadata_path = os.path.join(
    OUTPUT, "augmentation_metadata.csv"
)

with open(
    metadata_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "folder",
            "original_file",
            "sample_rate",
            "label"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\nAugmentation completed!")
print("Generated recordings:", len(records))
