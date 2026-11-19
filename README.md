# Face Expression Detector

Detect faces on a webcam stream or in a still image, then classify the visible expression of each face. MediaPipe's BlazeFace finds the faces. OpenCV DNN runs a CNN trained on FER-2013 with published Keras weights.

![Example image with one detected face and its FER-2013 expression label](examples/annotated.jpg)

The expression score is the classifier's softmax output for one visible facial crop. The label describes the model's image category.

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

The Keras and OpenCV DNN implementations were checked on identical crops. The project uses the pretrained expression checkpoint for inference.

```bash
python -m unittest discover -s tests
```

## Credits

- FER-2013 weights and architecture from [ibhanu/emotion-detection](https://github.com/ibhanu/emotion-detection/tree/b6bb9fb3da85efbb7f932241a4c6196dcaa561b1) and its cited work.
- BlazeFace short-range face detector from [Google MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector).
- NASA photograph of Eileen Collins, in the public domain and distributed by [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).

See [LICENSE](LICENSE) for this project's source code.

CI checks installation, dependency compatibility, unit tests and CLI examples on Python 3.12 for each push and pull request. You can also run it from the Actions tab.
The integration test downloads the checksum-verified model files and runs still-image inference.
