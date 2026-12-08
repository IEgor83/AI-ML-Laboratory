
from pathlib import Path
import time
from collections import Counter

import cv2
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR / "samples" / "test_video.mp4"
OUTPUT_PATH = BASE_DIR / "output" / "detected_video.mp4"

MODEL_NAME = "yolo11n.pt"
IMAGE_SIZE = 640


def main():
    # Загружаем предобученную модель
    print(f"Loading YOLO model: {MODEL_NAME}")
    start_loading = time.perf_counter()

    model = YOLO(MODEL_NAME)

    loading_time = time.perf_counter() - start_loading
    print(f"Model loaded in {loading_time:.2f} seconds")

    # Открываем исходное видео
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Создаём папку для результата
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Настраиваем запись выходного видео
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video")

    print("\nStarting object detection...")
    print(f"Total frames: {frame_count}")

    class_counts = Counter()
    total_detections = 0
    processed_frames = 0
    inference_time_total = 0

    start_processing = time.perf_counter()

    while True:
        success, frame = cap.read()

        if not success:
            break

        # Обнаруживаем объекты на текущем кадре
        start_inference = time.perf_counter()

        results = model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False
        )

        inference_time_total += time.perf_counter() - start_inference

        result = results[0]

        # Подсчитываем обнаруженные объекты
        if result.boxes is not None:
            for class_id in result.boxes.cls.tolist():
                class_name = model.names[int(class_id)]
                class_counts[class_name] += 1
                total_detections += 1

        # Рисуем рамки и названия классов
        annotated_frame = result.plot()

        # Записываем обработанный кадр
        writer.write(annotated_frame)

        processed_frames += 1

        if processed_frames % 50 == 0:
            print(f"Processed frames: {processed_frames}/{frame_count}")

    total_processing_time = time.perf_counter() - start_processing

    cap.release()
    writer.release()

    # Выводим результаты
    average_inference_time = (
        inference_time_total / processed_frames * 1000
        if processed_frames else 0
    )

    processing_fps = (
        processed_frames / total_processing_time
        if total_processing_time else 0
    )

    print("\nObject Detection Results")
    print("=" * 40)
    print(f"Processed frames: {processed_frames}")
    print(f"Total detections: {total_detections}")
    print(f"Unique object classes: {len(class_counts)}")
    print(f"Model loading time: {loading_time:.2f} seconds")
    print(f"Total processing time: {total_processing_time:.2f} seconds")
    print(f"Average inference time per frame: {average_inference_time:.2f} ms")
    print(f"Processing speed: {processing_fps:.2f} FPS")

    print("\nDetected objects:")
    for class_name, count in class_counts.most_common():
        print(f"{class_name}: {count}")

    print(f"\nOutput video saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
