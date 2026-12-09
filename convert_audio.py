
import pyttsx3
import os

# Make sure audio folder exists
os.makedirs("audio", exist_ok=True)

# Initialize Windows speech engine
engine = pyttsx3.init()

# Set speaking speed
engine.setProperty("rate", 145)

# Text for VocalHealth testing
text = """
Hello, my name is Devan.
Today I am testing my voice using VocalHealth AI.
I am speaking naturally at a comfortable speed.
I want to understand my pitch, speaking clarity,
voice quality and breathing patterns.
"""

# Generate WAV directly
engine.save_to_file(text, "audio/test_voice.wav")
engine.runAndWait()

print("Voice generated successfully!")
print("File: audio/test_voice.wav")
