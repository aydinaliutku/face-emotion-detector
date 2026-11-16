"""Classify visible facial expressions in a webcam stream or a still image."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from expression_model import EXPRESSION_LABELS, FACE_SIZE, load_expression_model

MODEL_DIR = Path(__file__).resolve().parent / "model"


def crop_box(box, image_shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    height, width = image_shape[:2]
    if box.width <= 0 or box.height <= 0:
        return None
    margin_x, margin_y = round(box.width * 0.1), round(box.height * 0.1)
    x1, y1 = max(0, box.origin_x - margin_x), max(0, box.origin_y - margin_y)
    x2 = min(width, box.origin_x + box.width + margin_x)
    y2 = min(height, box.origin_y + box.height + margin_y)
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def predict_frame(frame: np.ndarray, face_detector, expression_model) -> list:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    boxes = []
    for detection in result.detections:
        box = crop_box(detection.bounding_box, frame.shape)
        if box is not None:
            boxes.append(box)
    if not boxes:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    crops = [cv2.resize(gray[y1:y2, x1:x2], FACE_SIZE) for x1, y1, x2, y2 in boxes]
    batch = np.stack(crops).astype(np.float32)[:, None, :, :] / 255.0
    expression_model.setInput(batch)
    scores = expression_model.forward()
    return [
        (box, EXPRESSION_LABELS[index], float(row[index]))
        for box, row, index in zip(boxes, scores, scores.argmax(axis=1), strict=True)
    ]


def annotate(frame: np.ndarray, predictions: list) -> np.ndarray:
    output = frame.copy()
    color = (150, 237, 128)
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    for (x1, y1, x2, y2), label, score in predictions:
        cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        text = f"{label} {score:.0%}"
        (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
        text_y = max(y1, height + baseline + 5)
        cv2.rectangle(output, (x1, text_y - height - baseline - 5), (x1 + width + 8, text_y), color, -1)
        cv2.putText(output, text, (x1 + 4, text_y - baseline - 2), font, scale, (20, 25, 22), thickness, cv2.LINE_AA)
    return output


def run_camera(camera: int, stride: int, face_detector, expression_model) -> None:
    capture = cv2.VideoCapture(camera)
    frames = 0
    predictions = []
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open camera {camera}")
        while True:
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Camera {camera} stopped delivering frames")
            if frames % stride == 0:
                predictions = predict_frame(frame, face_detector, expression_model)
            frames += 1
            cv2.imshow("Face Expression Detector", annotate(frame, predictions))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        if frames:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    source.add_argument("--image", type=Path, help="Read a still image without opening a webcam")
    parser.add_argument("--output", type=Path, help="Annotated output for --image (default outputs/annotated.jpg)")
    parser.add_argument("--stride", type=int, default=5, help="Analyze every N webcam frames")
    parser.add_argument("--min-face-confidence", type=float, default=0.5)
    parser.add_argument("--emotion-weights", type=Path, default=MODEL_DIR / "emotion_detection_model.h5")
    parser.add_argument("--face-model", type=Path, default=MODEL_DIR / "blaze_face_short_range.tflite")
    args = parser.parse_args()
    if args.camera < 0 or args.stride < 1 or not 0 <= args.min_face_confidence <= 1:
        parser.error("Use a nonnegative camera index, a positive stride and confidence between 0 and 1")
    if args.output is not None and args.image is None:
        parser.error("--output requires --image")

    missing = [str(path) for path in (args.emotion_weights, args.face_model) if not path.is_file()]
    if missing:
        parser.error(f"Missing model files: {', '.join(missing)}. Run python fetch_models.py.")

    try:
        frame = None
        if args.image is not None:
            output = args.output or Path("outputs/annotated.jpg")
            if output.resolve() == args.image.resolve():
                raise ValueError("Choose an output path different from the input image")
            frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"Could not read {args.image}")
        expression_model = load_expression_model(args.emotion_weights)
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(args.face_model)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=args.min_face_confidence,
        )
        with mp.tasks.vision.FaceDetector.create_from_options(options) as face_detector:
            if frame is None:
                run_camera(args.camera, args.stride, face_detector, expression_model)
            else:
                predictions = predict_frame(frame, face_detector, expression_model)
                output.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(output), annotate(frame, predictions)):
                    raise OSError(f"Could not write {output}")
                print(f"Detected {len(predictions)} face(s). Saved {output}")
                for _, label, score in predictions:
                    print(f"{label}: {score:.1%}")
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
