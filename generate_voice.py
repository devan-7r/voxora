from gtts import gTTS

text = """
Hello, my name is Devan.
Today I am testing my voice using VocalHealth AI.
I am speaking naturally at a comfortable speed.
I want to understand my pitch, speaking clarity,
voice quality and breathing patterns.
"""

tts = gTTS(text=text, lang="en", slow=False)

tts.save("audio/test_voice.mp3")

print("Voice recording generated successfully!")