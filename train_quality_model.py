
import os
import csv
import random
import numpy as np
import librosa
import soundfile as sf
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

# Reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Settings
SAMPLE_RATE = 16000
N_MELS = 64
EPOCHS = 15
BATCH_SIZE = 8

classes = [
    "clear",
    "noisy",
    "low_volume",
    "background_interference"
]

label_map = {name: i for i, name in enumerate(classes)}

# Load metadata
records = []

with open("dataset/metadata.csv", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        records.append({
            "path": os.path.join(
                "dataset/source_clear", row["filename"]
            ),
            "original": row["filename"],
            "label": "clear"
        })

with open(
    "dataset/augmentation_metadata.csv",
    encoding="utf-8"
) as file:
    for row in csv.DictReader(file):
        records.append({
            "path": os.path.join(
                "dataset", row["folder"], row["filename"]
            ),
            "original": row["original_file"],
            "label": row["label"]
        })

# Split by original recording to prevent data leakage
originals = sorted(set(r["original"] for r in records))
random.shuffle(originals)

train_originals = set(originals[:20])
test_originals = set(originals[20:])

train_records = [
    r for r in records if r["original"] in train_originals
]

test_records = [
    r for r in records if r["original"] in test_originals
]

print("Training recordings:", len(train_records))
print("Testing recordings:", len(test_records))

# Convert audio into log-mel spectrograms

def extract_features(path):

    audio, sr = sf.read(path, dtype="float32")

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample to 16000 Hz
    if sr != SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    # Make every recording exactly 10 seconds
    required_length = SAMPLE_RATE * 10

    if len(audio) > required_length:
        audio = audio[:required_length]

    elif len(audio) < required_length:
        padding = required_length - len(audio)
        audio = np.pad(audio, (0, padding))

    # Extract mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=256,
        n_mels=N_MELS
    )

    log_mel = np.log(mel + 1e-6)

    return log_mel.astype(np.float32)


print("\nExtracting audio features...")

X_train = np.array([
    extract_features(r["path"]) for r in train_records
])

X_test = np.array([
    extract_features(r["path"]) for r in test_records
])

y_train = np.array([
    label_map[r["label"]] for r in train_records
])

y_test = np.array([
    label_map[r["label"]] for r in test_records
])

# Normalise using training data only
mean = float(X_train.mean())
std = float(X_train.std()) + 1e-6

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# Add channel dimension for CNN
X_train = torch.tensor(X_train[:, None, :, :])
X_test = torch.tensor(X_test[:, None, :, :])

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

# CNN architecture
class QualityCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# Train model
model = QualityCNN()

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nTraining started...")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for inputs, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {total_loss / len(train_loader):.4f}"
    )

# Evaluate model
model.eval()

with torch.no_grad():
    outputs = model(X_test)
    predictions = torch.argmax(outputs, dim=1)

    accuracy = (
        (predictions == y_test).float().mean().item()
    ) * 100

print("\nTesting completed!")
print(f"Test accuracy: {accuracy:.2f}%")

# Save model
os.makedirs("models", exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "mean": mean,
        "std": std,
        "sample_rate": SAMPLE_RATE,
        "n_mels": N_MELS
    },
    "models/recording_quality_model.pth"
)

print("\nModel saved successfully!")
print("Location: models/recording_quality_model.pth")
