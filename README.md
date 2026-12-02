# Face Expression Detector

Detect faces on a webcam stream or in a still image, then classify the visible expression of each face. MediaPipe's BlazeFace finds the faces. OpenCV DNN runs a CNN trained on FER-2013 with published Keras weights.

![The expression pipeline annotating a prerecorded NASA clip](examples/stride-preview.gif)

The expression score is the classifier's softmax output for one visible facial crop. The label describes the model's image category.
This project implements the face-crop pipeline, Keras-to-ONNX conversion, and batched OpenCV inference using a published FER-2013 checkpoint. A [still-image example](examples/annotated.jpg) is also available.

## Quick start

Use Python 3.12 in a virtual environment. On Debian or Ubuntu, install `libgl1` and `libgles2` for OpenCV and MediaPipe if they are missing.

```bash
python -m pip install -r requirements.txt
python fetch_models.py
python detector.py --image examples/astronaut.jpg --output outputs/annotated.jpg
```

The setup script fetches the two models into `model/` and verifies SHA-256 checksums. The still-image command can run without a webcam or a display window.

## Webcam

```bash
python detector.py --camera 0 --stride 5
```

This mode opens a desktop window. Press **Q** or **Esc** to close it. The detector analyzes the first frame and then every fifth frame by default. It draws the most recent labels between analyses. Webcam frames are processed in memory. The image mode writes only the requested annotated file.

## Inference pipeline

1. Run the MediaPipe Face Detector on an RGB frame.
2. Clip each bounding box to the image and resize the grayscale crops to 48 × 48.
3. Rebuild the original CNN inference graph in ONNX from the HDF5 weights. Convert Keras's channel layout for OpenCV DNN.
4. Score all face crops in one batch using the upstream class order. Draw the top label and its score.

## Performance and conversion check

```bash
python benchmark.py --video examples/nasa-replay.mp4
```

The [replay run](examples/stride-benchmark.json) used 45 frames at 400 × 300 px on an AMD EPYC 9V74 CPU with one OpenCV thread. Processing time includes rendering the annotations and excludes video decoding, display, and writing. Between inference frames the webcam code keeps the last labels and boxes, so stride 5 can leave overlays behind a moving face.

| Stride | Inference frames | Detected faces per inference | Median inference (ms) | Processing/frame (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 45 | 1–2 | 7.18 | 7.58 |
| 5 | 9 | 1 | 6.57 | 1.50 |

The [Keras conversion check](examples/conversion-check.json) compares the full score vector on four fixed crops. The largest absolute difference was about 7.2 × 10⁻⁷ and all top labels matched. To reproduce it on Linux, add `tensorflow-cpu==2.21.0` to the environment and run `python check_conversion.py`.

## Verify

```bash
python -m unittest discover -s tests
```

## Credits

- FER-2013 weights and architecture from [ibhanu/emotion-detection](https://github.com/ibhanu/emotion-detection/tree/b6bb9fb3da85efbb7f932241a4c6196dcaa561b1) and its cited work.
- BlazeFace short-range face detector from [Google MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector).
- NASA photograph of Eileen Collins, in the public domain and distributed by [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).
- The video example is a silent, cropped, three-second excerpt starting at 3:00 from [NASA astronaut discusses life in space with the Washington Post](https://commons.wikimedia.org/wiki/File:NASA_astronaut_discusses_life_in_space_with_the_Washington_Post_(iss074m263451553).webm), a NASA public-domain recording. The GIF shows the detector output on that excerpt.

See [LICENSE](LICENSE) for this project's source code.

CI checks installation, dependency compatibility, unit tests and CLI examples on Python 3.12 for each push and pull request. You can also run it from the Actions tab.
The integration test downloads the checksum-verified model files and runs still-image inference.
