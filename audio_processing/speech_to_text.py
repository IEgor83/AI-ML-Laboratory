
from pathlib import Path
import time

import soundfile as sf
from transformers import pipeline


MODEL_NAME = "openai/whisper-tiny"

BASE_DIR = Path(__file__).resolve().parent
AUDIO_PATH = BASE_DIR / "samples" / "test_audio.wav"
OUTPUT_PATH = BASE_DIR / "output" / "transcription.txt"


def main():
    print("Loading Whisper Tiny model...")

    start_loading = time.perf_counter()

    transcriber = pipeline(
        task="automatic-speech-recognition",
        model=MODEL_NAME,
        device=-1
    )

    loading_time = time.perf_counter() - start_loading

    print("Whisper Tiny successfully loaded!")
    print(f"Model loading time: {loading_time:.2f} seconds")

    print("\nLoading audio file...")

    audio, sample_rate = sf.read(AUDIO_PATH, dtype="float32")

    print("Audio successfully loaded!")
    print("Sample rate:", sample_rate, "Hz")

    print("\nStarting speech recognition...")

    start_inference = time.perf_counter()

    result = transcriber(
        {
            "raw": audio,
            "sampling_rate": sample_rate
        },
        generate_kwargs={
            "language": "english",
            "task": "transcribe"
        }
    )

    inference_time = (time.perf_counter() - start_inference) * 1000

    recognized_text = result["text"].strip()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(recognized_text, encoding="utf-8")

    print("\nSpeech recognition results:")
    print("Recognized text:", recognized_text)
    print(f"Inference time: {inference_time:.2f} ms")
    print("Transcription saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
