
import soundfile as sf
import librosa
from pathlib import Path

AUDIO_PATH = Path(__file__).resolve().parent / "samples" / "test_audio.wav"

print("Loading audio file...")

audio, sample_rate = sf.read(AUDIO_PATH)

duration = len(audio) / sample_rate

print("\nAudio information:")
print("Sample rate:", sample_rate, "Hz")
print("Duration:", round(duration, 2), "seconds")
print("Channels:", 1 if audio.ndim == 1 else audio.shape[1])
print("Audio shape:", audio.shape)

print("\nLibrosa check:")
print("Audio successfully loaded:", len(audio) > 0)
print("Duration:", round(librosa.get_duration(y=audio, sr=sample_rate), 2), "seconds")
