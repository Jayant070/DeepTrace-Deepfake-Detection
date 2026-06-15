# DeepTrace – Deepfake Video Detection Web Application

DeepTrace is a web-based deepfake detection system that analyzes uploaded videos and predicts whether they are authentic or manipulated. The application uses a MobileNetV3-based deep learning model and performs video-level classification through majority voting on predictions generated from uniformly sampled video frames.

## Features

- Deepfake detection for uploaded videos
- MobileNetV3-based frame classification
- Uniform frame sampling using OpenCV
- Video-level prediction through majority voting
- Confidence score generation
- Interactive Flask web interface

## Tech Stack

- Python
- Flask
- PyTorch
- OpenCV
- NumPy
- Pillow
- HTML/CSS/JavaScript

## Project Workflow

1. User uploads a video.
2. Frames are extracted using OpenCV.
3. Selected frames are preprocessed and passed through MobileNetV3.
4. Frame-level predictions are generated.
5. Majority voting determines the final video classification.
6. Results are displayed with confidence metrics.

## Installation

```bash
git clone <repository-url>
cd DeepTrace

pip install -r requirements.txt
python app.py
```

The application will run locally on:

```text
http://localhost:5000
```

## Project Structure

```text
DeepTrace/
│
├── app.py
├── requirements.txt
├── templates/
├── static/
└── README.md
```

## Future Improvements

- Temporal deepfake analysis using video transformers
- Support for multiple deepfake datasets
- GPU inference optimization
- Cloud deployment