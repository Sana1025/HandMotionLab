# HandMotion Lab

A small real-time computer vision project that tracks hands from a webcam, draws the 21 hand landmarks, recognizes a few hand poses, and leaves a short trail behind the index fingertip. It has both a Streamlit web interface and a simple OpenCV desktop runner.

This is an original implementation inspired by the general idea of webcam hand tracking. It uses Google's pretrained MediaPipe Hand Landmarker for landmark detection. The gesture rules, smoothing, display, and application flow are written for this project.

## What it does

- Tracks up to two hands from a webcam.
- Draws the hand skeleton and identifies left/right hands.
- Labels **Open palm**, **Fist**, **Peace**, or **Point** using geometric rules over landmarks.
- Stabilizes labels across several frames so they do not flicker.
- Draws a short motion trail for the index fingertip.
- Shows the live frame rate and a count of visible hands.

## Setup on Windows

Use Python 3.13. Open PowerShell in this folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The first launch downloads the official MediaPipe hand landmark model into `models/`. Open the local URL shown in the terminal and allow camera access in your browser. Use the app's **Start** and **Stop** controls to manage the camera. To use the standalone OpenCV window instead, run `python main.py --camera 0`.

## Setup on macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

For the standalone OpenCV window, run `python main.py`.

## How it works

1. OpenCV reads webcam frames.
2. MediaPipe predicts 21 landmark positions for each visible hand.
3. The project smooths landmark movement and checks finger bends and fingertip distances to estimate a pose.
4. A short voting window stabilizes the pose label, then OpenCV draws the skeleton, label, and fingertip trail.

The pose labels come from simple rules, not a gesture-trained classifier. Lighting, hand angle, occlusion, and camera quality can affect tracking. Test with a plain background and keep the hand inside the image.

## Project structure

```text
HandMotionLab/
|-- main.py             # Camera loop, model loading, drawing, and CLI
|-- streamlit_app.py    # Interactive browser interface
|-- requirements.txt    # Python dependencies
`-- README.md           # Setup and project notes
```

## Next improvements

- Collect your own landmark examples and train a small gesture classifier.
- Compare pose accuracy in different lighting and hand orientations.
- Save landmark coordinates to CSV for later analysis.
- Add a calibration step for the user's hand and camera position.

## Camera and privacy notes

The live camera requires browser permission. When you run this app on your own computer, frames are processed by that local app. If you deploy it to a remote hosting service, webcam frames are sent to that server for processing. Remote camera access also needs HTTPS and a working WebRTC ICE/STUN configuration.

