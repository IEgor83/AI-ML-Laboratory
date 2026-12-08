
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "output" / "classification_results.txt"

# Expected ImageNet classes for test images
EXPECTED_CLASSES = {
    "airplane.jpg": "airliner",
    "banana.jpg": "banana",
    "car.jpg": "jeep",
    "cat.jpg": "tabby",
    "dog.jpg": "Pembroke"
}


def main():
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Results file not found: {RESULTS_PATH}\n"
            "Run image_classification.py first."
        )

    content = RESULTS_PATH.read_text(encoding="utf-8")

    results = {}
    current_image = None

    for line in content.splitlines():
        image_match = re.match(r"Image: (.+)", line)

        if image_match:
            current_image = image_match.group(1)
            results[current_image] = {
                "predictions": [],
                "inference_time": None
            }
            continue

        if current_image is None:
            continue

        prediction_match = re.match(
            r"\d+\.\s+([a-zA-Z0-9_]+):",
            line
        )

        if prediction_match:
            results[current_image]["predictions"].append(
                prediction_match.group(1)
            )

        time_match = re.match(
            r"Inference time: ([\d.]+) ms",
            line
        )

        if time_match:
            results[current_image]["inference_time"] = float(
                time_match.group(1)
            )

    top1_correct = 0
    top3_correct = 0
    inference_times = []

    print("Image Classification Evaluation")
    print("=" * 60)

    for image_name, expected_class in EXPECTED_CLASSES.items():
        if image_name not in results:
            print(f"\nWARNING: No results for {image_name}")
            continue

        predictions = results[image_name]["predictions"]
        inference_time = results[image_name]["inference_time"]

        if not predictions:
            print(f"\nWARNING: No predictions for {image_name}")
            continue

        top1_match = predictions[0] == expected_class
        top3_match = expected_class in predictions[:3]

        if top1_match:
            top1_correct += 1

        if top3_match:
            top3_correct += 1

        if inference_time is not None:
            inference_times.append(inference_time)

        print(f"\nImage: {image_name}")
        print(f"Expected class: {expected_class}")
        print(f"Predicted class: {predictions[0]}")
        print(f"Top-1 correct: {top1_match}")
        print(f"Top-3 correct: {top3_match}")

    total = sum(
        1 for name in EXPECTED_CLASSES
        if name in results and results[name]["predictions"]
    )

    if total == 0:
        raise ValueError("No valid classification results found.")

    top1_accuracy = top1_correct / total
    top3_accuracy = top3_correct / total

    print("\n" + "=" * 60)
    print("Evaluation Metrics")
    print("=" * 60)

    print(
        f"Top-1 Accuracy: {top1_accuracy:.4f} "
        f"({top1_accuracy * 100:.2f}%)"
    )

    print(
        f"Top-3 Accuracy: {top3_accuracy:.4f} "
        f"({top3_accuracy * 100:.2f}%)"
    )

    if inference_times:
        average_time = sum(inference_times) / len(inference_times)

        print(
            f"Average inference time: "
            f"{average_time:.2f} ms"
        )

        print(
            f"Minimum inference time: "
            f"{min(inference_times):.2f} ms"
        )

        print(
            f"Maximum inference time: "
            f"{max(inference_times):.2f} ms"
        )


if __name__ == "__main__":
    main()
