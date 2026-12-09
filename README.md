# gesture-controlled-virtual-keyboard
A virtual keyboard created using OpenCV and MediaPipe to track hand-gestures and implement a typing motion to imitate actual pressing of keys on the screen.

Installation

Clone the repository:
git clone [gesture-controlled-virtual-keyboard](https://github.com/mohsin2903/gesture-controlled-virtual-keyboard)

Create a virtual environment:
python -m venv .venv

Activate it on Windows PowerShell:
.\.venv\Scripts\Activate.ps1

Install dependencies:
pip install opencv-python mediapipe PySide6 pynput numpy

Download the MediaPipe Hand Landmarker model and place hand_landmarker.task in the same directory as the Python script.

Run:
python virtual-keyboard.py

Status of this Project:
Actively under development.
