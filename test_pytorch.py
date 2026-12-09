
import torch
import torchaudio
import librosa

print("PyTorch:", torch.__version__)
print("TorchAudio:", torchaudio.__version__)
print("Librosa:", librosa.__version__)

print("GPU available:", torch.cuda.is_available())

print("VocalHealth AI is ready!")
