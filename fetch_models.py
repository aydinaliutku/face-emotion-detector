"""Download and verify the two published model files used by detector.py."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODELS = {
    "emotion_detection_model.h5": (
        "https://raw.githubusercontent.com/ibhanu/emotion-detection/"
        "b6bb9fb3da85efbb7f932241a4c6196dcaa561b1/model.h5",
        "9e58be8fe84b94c02f13d17174943cac53347e35411c9dcdd8165a8a27c99272",
    ),
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    ),
}


def fetch(destination: Path, url: str, checksum: str) -> None:
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{destination} already exists with a different checksum. Choose a different directory.")
        print(f"Verified {destination}")
        return

    with urlopen(url, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {destination.name}")
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        path = Path(temp.name)
        temp.write(content)
    try:
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    print(f"Downloaded and verified {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent / "model")
    args = parser.parse_args()
    try:
        args.directory.mkdir(parents=True, exist_ok=True)
        for name, (url, checksum) in MODELS.items():
            fetch(args.directory / name, url, checksum)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
