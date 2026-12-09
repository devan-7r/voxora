
from faster_whisper import WhisperModel
import librosa

# Step 1: Load audio
audio_path = "audio/test_voice.wav"

audio, sr = librosa.load(
    audio_path,
    sr=16000,
    mono=True
)

duration = len(audio) / sr

print("Voice recording loaded!")
print("Recording duration:", round(duration, 2), "seconds")

# Step 2: Load Whisper model
print("\nLoading speech recognition model...")

model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)

# Step 3: Transcribe speech
print("Analysing speech...")

segments, info = model.transcribe(
    audio_path,
    word_timestamps=True
)

segments = list(segments)

# Step 4: Collect speech information
all_words = []
speech_duration = 0
pause_durations = []

previous_end = None

for segment in segments:

    speech_duration += segment.end - segment.start

    if segment.words:
        for word in segment.words:
            all_words.append(word.word)

            if previous_end is not None:
                pause = word.start - previous_end

                if pause > 0.25:
                    pause_durations.append(pause)

            previous_end = word.end

# Step 5: Calculate speaking speed
word_count = len(all_words)

if speech_duration > 0:
    speaking_rate = (word_count / speech_duration) * 60
else:
    speaking_rate = 0

total_pause = sum(pause_durations)

# Step 6: Display results
print("\n========== VOCALHEALTH SPEECH ANALYSIS ==========")

print("Detected language:", info.language)
print("Total words:", word_count)
print(f"Speaking duration: {speech_duration:.2f} seconds")
print(f"Speaking rate: {speaking_rate:.2f} words/minute")
print("Number of pauses:", len(pause_durations))
print(f"Total detected pauses: {total_pause:.2f} seconds")

print("\nTranscription:")

for word in all_words:
    print(word, end=" ")

print("\n\n=================================================")
print("Speech analysis completed!")
