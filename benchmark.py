"""Replay one video with two webcam strides and measure CPU processing."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import mediapipe as mp

from detector import MODEL_DIR, annotate, predict_frame
from expression_model import load_expression_model


def read_clip(path: Path, limit: int):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise OSError(f"Could not open {path}")
        fps = video.get(cv2.CAP_PROP_FPS)
        frames = []
        while len(frames) < limit:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(frame)
        if not frames or fps <= 0:
            raise ValueError("A readable video with a frame rate is required")
        return frames, fps
    finally:
        video.release()


def measure(frames, face_detector, classifier, stride, writer=None):
    times = []
    face_counts = []
    predictions = []
    processing = 0.0
    for index, frame in enumerate(frames):
        start = perf_counter()
        if index % stride == 0:
            predictions = predict_frame(frame, face_detector, classifier)
            times.append(perf_counter() - start)
            face_counts.append(len(predictions))
        annotated = annotate(frame, predictions)
        processing += perf_counter() - start
        if writer is not None:
            writer.write(annotated)
    return {
        "stride": stride, "frames": len(frames), "inference_frames": len(times),
        "faces_detected_per_inference": [min(face_counts), max(face_counts)],
        "median_inference_ms": round(1000 * median(times), 3),
        "processing_ms_per_frame": round(1000 * processing / len(frames), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=60, help="Maximum number of frames to replay")
    parser.add_argument("--annotated-video", type=Path, help="Optional MP4 preview at stride 1")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if args.annotated_video and args.annotated_video.resolve() == args.video.resolve():
        parser.error("Choose an output path different from the input video")
    cv2.setNumThreads(1)
    try:
        frames, fps = read_clip(args.video, args.frames)
        height, width = frames[0].shape[:2]
        classifier = load_expression_model(MODEL_DIR / "emotion_detection_model.h5")
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_DIR / "blaze_face_short_range.tflite")),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=0.5,
        )
        writer = None
        if args.annotated_video:
            args.annotated_video.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(args.annotated_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        try:
            if writer is not None and not writer.isOpened():
                raise OSError(f"Could not write {args.annotated_video}")
            with mp.tasks.vision.FaceDetector.create_from_options(options) as face_detector:
                predict_frame(frames[0], face_detector, classifier)
                runs = [measure(frames, face_detector, classifier, stride, writer if stride == 1 else None)
                        for stride in (1, 5)]
        finally:
            if writer is not None:
                writer.release()
        with args.video.open("rb") as source:
            video_checksum = hashlib.file_digest(source, "sha256").hexdigest()
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "video": args.video.name, "video_sha256": video_checksum,
        "image_size": [width, height], "source_fps": fps, "opencv_threads": 1,
        "python": platform.python_version(), "opencv": cv2.__version__, "mediapipe": mp.__version__, "runs": runs,
    }, indent=2))


if __name__ == "__main__":
    main()
