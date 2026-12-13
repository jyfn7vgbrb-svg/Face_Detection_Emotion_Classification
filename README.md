# Face Detection & Emotion Classification
<img width="1280" height="640" alt="banner" src="https://github.com/user-attachments/assets/31e2c6dc-bf65-4b90-acff-58bac1d8dd47" />

A deep learning project for **real-time face detection and emotion classification** with convolutional neural networks (CNNs). The program finds a face in the webcam feed and predicts its emotion.

## Features

* Face detection with a custom-trained CNN (bounding-box regression)
* Emotion classification with a CNN trained on 48×48 grayscale faces
* Real-time webcam inference with OpenCV
* 7 emotion classes: Angry, Disgusted, Fearful, Happy, Neutral, Sad, Surprised

## How it works

```text
Webcam frame
      │
      ▼
Face detection model (150×150 grayscale) → face coordinates
      │
      ▼
Face cropping
      │
      ▼
Emotion model (48×48 grayscale) → emotion label
      │
      ▼
Box and label drawn on the frame
```

## Emotion Classes

| Label | Emotion   |
| ----- | --------- |
| 0     | Angry     |
| 1     | Disgusted |
| 2     | Fearful   |
| 3     | Happy     |
| 4     | Neutral   |
| 5     | Sad       |
| 6     | Surprised |

## Project Structure

```text
├── cam.py               # real-time webcam app
├── face.ipynb           # training the face detection model
├── emotion.ipynb        # training the emotion classification model
├── face_model.pkl       # trained face detection model
├── emotion_model.pkl    # trained emotion model
├── requirements.txt
└── README.md
```

## Datasets

The datasets are not included in this repository. Download them from Kaggle:

* Face detection: [Human Faces Object Detection](https://www.kaggle.com/datasets/sbaghbidi/human-faces-object-detection)
  (put `faces.csv` and the `images/` folder next to `face.ipynb`)
* Emotion classification: [FER Emotion Detection](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer)
  (put the `train/` and `test/` folders next to `emotion.ipynb`)

## Installation

```bash
git clone https://github.com/jyfn7vgbrb-svg/Face_Detection_Emotion_Classification.git
cd Face_Detection_Emotion_Classification
python -m venv venv
```

Activate the environment:

* Windows: `venv\Scripts\activate`
* Linux / macOS: `source venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python cam.py
```

The webcam opens, a box is drawn around the detected face and the predicted emotion is shown above it. Press **ESC** to quit.

## Results

* Emotion model: ~48% validation accuracy after 15 epochs
* Face model: ~18 pixels mean absolute error on 150×150 images

## Future Improvements

* Improve emotion accuracy (Dropout, BatchNormalization, data augmentation)
* Support multiple faces in one frame
* Save models in Keras format (`.keras`) instead of Pickle
* Deploy as a web application

## Technologies Used

Python, OpenCV, NumPy, TensorFlow / Keras, Matplotlib, Pandas

## Author

**Erik Hovhannisyan**

## License

MIT License
