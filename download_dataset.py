
from datasets import load_dataset, Audio
import soundfile as sf
import numpy as np
import os
import csv
import io

OUTPUT = "dataset/source_clear"
os.makedirs(OUTPUT, exist_ok=True)

# Load the dataset without TorchCodec audio decoding
data = load_dataset(
    "openslr/librispeech_asr",
    split="train.clean.100",
    streaming=True
)

# Disable automatic audio decoding
data = data.cast_column("audio", Audio(decode=False))

seen_speakers = set()
records = []
count = 0

for sample in data:

    speaker = sample["speaker_id"]

    if speaker in seen_speakers:
        continue

    audio_info = sample["audio"]

    try:
        # Read audio directly using SoundFile
        if audio_info["bytes"] is not None:
            waveform, sample_rate = sf.read(
                io.BytesIO(audio_info["bytes"]),
                dtype="float32"
            )
        else:
            waveform, sample_rate = sf.read(
                audio_info["path"],
                dtype="float32"
            )

        # Convert stereo to mono if necessary
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)

        # Skip recordings shorter than 8 seconds
        if len(waveform) < sample_rate * 8:
            continue

        # Keep only the first 10 seconds
        waveform = waveform[:sample_rate * 10]

        filename = f"clear_{count + 1:03d}.wav"
        filepath = os.path.join(OUTPUT, filename)

        sf.write(filepath, waveform, sample_rate)

        seen_speakers.add(speaker)

        records.append({
            "filename": filename,
            "speaker_id": speaker,
            "sample_rate": sample_rate,
            "label": "clear"
        })

        count += 1

        print(f"Downloaded {count}/25: {filename}")

        if count == 25:
            break

    except Exception as error:
        print("Skipping one recording:", error)

# Save metadata
with open(
    "dataset/metadata.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "speaker_id",
            "sample_rate",
            "label"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\nDataset preparation completed!")
print("Total recordings:", count)
