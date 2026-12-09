
import numpy as np
import librosa
import soundfile as sf
import torch
import torch.nn as nn

# Model settings
SAMPLE_RATE = 16000
N_MELS = 64

classes = [
    "clear",
    "noisy",
    "low_volume",
    "background_interference"
]

# Same CNN architecture used during training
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
        return self.classifier(self.features(x))


# Load trained model
checkpoint = torch.load(
    "models/recording_quality_model.pth",
    map_location="cpu",
    weights_only=True
)

model = QualityCNN()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

mean = checkpoint["mean"]
std = checkpoint["std"]

# Get recording path
audio_path = input("Enter your WAV file path: ")

# Read audio
audio, sr = sf.read(audio_path, dtype="float32")

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

# Resample to 16 kHz
if sr != SAMPLE_RATE:
    audio = librosa.resample(
        audio,
        orig_sr=sr,
        target_sr=SAMPLE_RATE
    )

# Use the first 10 seconds
required_length = SAMPLE_RATE * 10

audio = audio[:required_length]

if len(audio) < required_length:
    audio = np.pad(
        audio,
        (0, required_length - len(audio))
    )

# Extract mel spectrogram
mel = librosa.feature.melspectrogram(
    y=audio,
    sr=SAMPLE_RATE,
    n_fft=1024,
    hop_length=256,
    n_mels=N_MELS
)

features = np.log(mel + 1e-6).astype(np.float32)

# Normalize using training statistics
features = (features - mean) / std

# Convert to PyTorch tensor
input_tensor = torch.tensor(features).unsqueeze(0).unsqueeze(0)

# Predict
with torch.no_grad():
    outputs = model(input_tensor)
    probabilities = torch.softmax(outputs, dim=1)[0]

prediction = torch.argmax(probabilities).item()

print("\n========== VOCALHEALTH AI ==========")
print("Recording classification:", classes[prediction])
print("\nClass scores:")

for i, name in enumerate(classes):
    print(f"{name}: {probabilities[i].item() * 100:.2f}%")

print("===================================")
