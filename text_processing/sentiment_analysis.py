import time
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


class SentimentAnalyzer:
    def __init__(self):
        self.device = torch.device("cpu")

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        print("Loading sentiment analysis model...")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME
        )

        self.model.to(self.device)
        self.model.eval()

        print("Model successfully loaded!")

    def analyze(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty.")

        start_time = time.perf_counter()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=1)[0]

        predicted_class = torch.argmax(probabilities).item()
        label = self.model.config.id2label[predicted_class]

        inference_time = (time.perf_counter() - start_time) * 1000

        return {
            "text": text,
            "sentiment": label,
            "inference_time_ms": round(inference_time, 2),
            "confidence": round(
                probabilities[predicted_class].item(), 4
            ),
            "probabilities": {
                self.model.config.id2label[i]: round(
                    probabilities[i].item(), 4
                )
                for i in range(len(probabilities))
            }
        }


if __name__ == "__main__":
    analyzer = SentimentAnalyzer()

    test_texts = [
        "I really enjoyed this product. Everything works perfectly!",
        "The service was awful. I will never use it again.",
        "The quality is acceptable, but nothing special.",
        "I expected much more. Very disappointing.",
        "Absolutely fantastic experience!"
    ]

    print("\nSentiment analysis results:")

    for text in tqdm(test_texts, desc="Analyzing texts"):
        result = analyzer.analyze(text)

        print("\nText:", result["text"])
        print("Sentiment:", result["sentiment"])
        print("Confidence:", result["confidence"])
        print("Probabilities:", result["probabilities"])
        print("Inference time:", result["inference_time_ms"], "ms")
