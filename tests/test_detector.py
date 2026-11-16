import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from detector import crop_box, run_camera


class DetectorTests(unittest.TestCase):
    def test_crop_clips_to_bounds(self):
        box = SimpleNamespace(origin_x=-2, origin_y=35, width=30, height=22)
        self.assertEqual(crop_box(box, (48, 48, 3)), (0, 33, 31, 48))

    def test_crop_outside_frame_is_skipped(self):
        box = SimpleNamespace(origin_x=70, origin_y=70, width=12, height=10)
        self.assertIsNone(crop_box(box, (48, 48, 3)))

    def test_camera_analyzes_first_frame_and_releases_on_quit(self):
        capture = Mock()
        capture.read.return_value = True, np.zeros((10, 10, 3), dtype=np.uint8)
        with (patch("detector.cv2.VideoCapture", return_value=capture),
              patch("detector.cv2.imshow"),
              patch("detector.cv2.destroyAllWindows"),
              patch("detector.cv2.waitKey", return_value=ord("q")),
              patch("detector.predict_frame", return_value=[]) as predict):
            run_camera(0, 5, None, None)
        predict.assert_called_once()
        capture.release.assert_called_once()
