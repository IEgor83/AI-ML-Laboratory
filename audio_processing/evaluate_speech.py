
from pathlib import Path
import re

from jiwer import wer, cer


BASE_DIR = Path(__file__).resolve().parent

REFERENCE_PATH = BASE_DIR / "samples" / "reference.txt"
PREDICTION_PATH = BASE_DIR / "output" / "transcription.txt"


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def main():
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Reference not found: {REFERENCE_PATH}")

    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(
            f"Transcription not found: {PREDICTION_PATH}. "
            "Save the Whisper result first."
        )

    reference = REFERENCE_PATH.read_text(encoding="utf-8")
    prediction = PREDICTION_PATH.read_text(encoding="utf-8")

    reference = normalize_text(reference)
    prediction = normalize_text(prediction)

    word_error_rate = wer(reference, prediction)
    character_error_rate = cer(reference, prediction)

    print("Speech Recognition Evaluation")
    print("-" * 40)
    print("Reference:", reference)
    print("Prediction:", prediction)
    print("-" * 40)
    print(f"WER: {word_error_rate:.4f} ({word_error_rate * 100:.2f}%)")
    print(f"CER: {character_error_rate:.4f} ({character_error_rate * 100:.2f}%)")


if __name__ == "__main__":
    main()
