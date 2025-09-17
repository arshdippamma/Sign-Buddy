# 🤟 Sign Buddy

A real-time sign language translator application.
Built with **Python (TensorFlow, OpenCV, MediaPipe)**, it captures hand and body movements from a webcam and predicts ASL gestures, providing live translations on screen.

---

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-yellow)
![TensorFlow](https://img.shields.io/badge/framework-TensorFlow-orange)
![OpenCV](https://img.shields.io/badge/library-OpenCV-blue)

---

## 🚀 Features (Implemented so far)

- **Webcam capture** using OpenCV
- **Pose + hand landmark detection** with MediaPipe Holistic
- **LSTM model in TensorFlow** trained on collected gesture data
- Real-time predictions with confidence scores
- On-screen overlay showing live translations
- Dataset of 2,500+ frames captured and preprocessed

---

## 🔮 Future Plans

- Expand dataset for more ASL gestures
- Improve model generalization with data augmentation
- Add multi-word sentence translation support
- Build cross-platform desktop app (PyQt / Electron wrapper)
- Add deployment option to web (TensorFlow.js)

---

## 🧱 Tech Stack

- **Python 3.10+**
- **TensorFlow / Keras** – model training and inference
- **OpenCV** – webcam input and visualization
- **MediaPipe Holistic** – feature extraction (hands, face, pose)
- **NumPy / Pandas** – preprocessing and dataset handling

---

## 🛠️ Setup Instructions

### 1. Clone the repository

```
git clone https://github.com/arshdippamma/Sign-Buddy.git
cd Sign-Buddy
```

### 2. Set up virtual environment

```
python -m venv venv

# Linux
source venv/bin/activate

# Windows
venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. OPTIONAL: Collect training data from scratch

```
# Ensure virtual environment is activated

# Linux
source venv/bin/activate

# Windows
venv\Scripts\activate

# Delete existing training data

# Linux
rm -rf MP_Data

# Windows
rmdir /s /q MP_Data

# Collect training data by performing the actions 30 times each, ensuring it is captured in the camera frame
python data_collection.py
```

### 4. Train model

```
# Ensure virtual environment is activated

# Linux
source venv/bin/activate

# Windows
venv\Scripts\activate

# Train model
# NOTE: Default is 200 epochs, as this is a small dataset and we reach overfitting around 200 epochs.
python trainer.py

# OPTIONAL: Monitor training progress using TensorBoard
# In a new terminal, move to the Sign-Buddy directory and run:
cd Logs\train
tensorboard --logdir=.

# Then, open the http://localhost:6006/ link to monitor training progress in TensorBoard
```

### 5. Run Interactive App

```
# Ensure virtual environment is activated

# Linux
source venv/bin/activate

# Windows
venv\Scripts\activate

python sign_buddy.py
```

This will start the interactive app which translates ASL signs in real time using action detection.

## 🗂️ Project Structure

```
Sign-Buddy/
├── sign_buddy.py           # Interactive app for live ASL translation
├── data_collection.py      # Used for collecting data for model training
├── trainer.py              # Used for training model on collected data
├── evaluation.py           # Used for evaluating model accuracy
├── saved_data/             # Collected training frames (gitignored)
├── saved_models/                 # Saved trained models (gitignored)
├── MP_Data/                # Contains data used for model training
├── Logs
    └── train               # Contains the data to be displayed in TensorBoard
├── venv/                   # Virtual environment used for running all project python files
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 📌 Notes

- Requires a working webcam.

## 📚 Resources

- [MediaPipe Holistic GitHub](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/holistic.md)
- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- [OpenCV Documentation](https://docs.opencv.org/)

## 📄 License

MIT License. Feel free to modify, improve, and share.

## 🙌 Acknowledgments

- MediaPipe team for open-source holistic tracking
- TensorFlow contributors
- OpenCV maintainers
- ASL community resources