import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


class FaceWorkflowTests(unittest.TestCase):
    def test_model_download_and_still_image_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            models = root / "models"
            command = [sys.executable, "fetch_models.py", "--directory", str(models)]
            for _ in range(2):
                result = subprocess.run(
                    command, cwd=ROOT, capture_output=True, text=True, timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Verified", result.stdout)
            output = root / "annotated.jpg"
            detected = subprocess.run(
                [
                    sys.executable, "detector.py", "--image", "examples/astronaut.jpg",
                    "--output", str(output), "--face-model", str(models / "blaze_face_short_range.tflite"),
                    "--emotion-weights", str(models / "emotion_detection_model.h5"),
                ],
                cwd=ROOT, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(detected.returncode, 0, detected.stderr)
            self.assertIn("Detected 1 face(s)", detected.stdout)
            self.assertIsNotNone(cv2.imread(str(output)))
