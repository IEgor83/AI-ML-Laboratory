
from pathlib import Path
import time

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)
from tensorflow.keras.preprocessing import image
import numpy as np

# Project paths
BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"
OUTPUT_DIR = BASE_DIR / "output"

# Pretrained model
MODEL_NAME = "MobileNetV2"

def main():
    print(f"Loading {MODEL_NAME} model...")

    start_loading = time.perf_counter()

    model = MobileNetV2(
        weights="imagenet",
        include_top=True
    )

    loading_time = time.perf_counter() - start_loading

    print("Model successfully loaded!")
    print(f"Model loading time: {loading_time:.2f} seconds")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_files = list(SAMPLES_DIR.glob("*"))

    image_files = [
        file for file in image_files
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    if not image_files:
        raise FileNotFoundError(
            f"No images found in {SAMPLES_DIR}"
        )

    print(f"\nFound {len(image_files)} images.")
    print("\nStarting image classification...")

    results = []

    for image_path in image_files:
        print(f"\nProcessing: {image_path.name}")

        img = image.load_img(
            image_path,
            target_size=(224, 224)
        )

        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

        img_array = preprocess_input(img_array)

        start_inference = time.perf_counter()

        predictions = model.predict(
            img_array,
            verbose=0
        )

        inference_time = (
            time.perf_counter() - start_inference
        ) * 1000

        decoded_predictions = decode_predictions(
            predictions,
            top=3
        )[0]

        print("Top 3 predictions:")

        for rank, (class_id, label, score) in enumerate(
            decoded_predictions,
            start=1
        ):
            print(
                f"{rank}. {label}: {score:.4f} "
                f"({score * 100:.2f}%)"
            )

        print(f"Inference time: {inference_time:.2f} ms")

        results.append({
            "image": image_path.name,
            "predictions": decoded_predictions,
            "inference_time_ms": inference_time
        })

    # Save results
    output_file = OUTPUT_DIR / "classification_results.txt"

    with output_file.open("w", encoding="utf-8") as file:
        file.write(f"Image Classification Results - {MODEL_NAME}\n")
        file.write("=" * 60 + "\n\n")

        for result in results:
            file.write(f"Image: {result['image']}\n")

            for rank, (class_id, label, score) in enumerate(
                result["predictions"],
                start=1
            ):
                file.write(
                    f"{rank}. {label}: {score:.4f} "
                    f"({score * 100:.2f}%)\n"
                )

            file.write(
                f"Inference time: "
                f"{result['inference_time_ms']:.2f} ms\n"
            )
            file.write("\n")

    print("\nClassification completed!")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
