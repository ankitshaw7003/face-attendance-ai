# Face Attendance AI

Real-time facial recognition and automated attendance tracking using Python, OpenCV, and the `face_recognition` library.

## Features

- Face detection from webcam frames
- 128-dimensional facial embeddings
- Euclidean-distance-based identity matching
- Known and Unknown face classification
- Real-time webcam recognition
- Five-consecutive-frame identity confirmation to reduce transient false matches
- macOS AVFoundation camera backend for native webcam access
- Bounding-box and identity-label visualization
- Automated CSV attendance recording
- Duplicate attendance prevention during a session and per day
- Configurable recognition tolerance and camera index
- Platform-aware application data storage
- Runtime camera diagnostics and failure handling
- Unit and integration test coverage

## Technology Stack

- Python 3.11
- OpenCV
- face_recognition
- dlib
- NumPy
- pytest
- Ruff

## Architecture

```text
app/
├── main.py
├── attendance/
│   └── recorder.py
├── camera/
│   └── webcam_runner.py
├── core/
│   └── config.py
└── recognition/
    └── engine.py

tests/
├── test_attendance_recorder.py
├── test_config.py
├── test_recognition_engine.py
├── test_webcam_attendance_integration.py
└── test_webcam_runner.py
```

## Requirements

- Python 3.11
- A webcam
- A supported operating system: macOS, Windows, or Linux
- Native build tools may be required to install dlib
- Internet access may be required to download Python packages

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ankitshaw7003/face-attendance-ai.git
cd face-attendance-ai
```

### 2. Create a virtual environment

macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `face_recognition` package uses dlib, which may require platform-specific native build dependencies. If installation fails, consult the dlib and face_recognition installation documentation for your operating system.

## Register Known Faces

Create a directory for each person and place one or more clear enrollment photographs inside it.

```text
data/
└── known_faces/
    ├── Ankit Shaw/
    │   ├── photo1.jpg
    │   └── photo2.png
    └── Rahul Das/
        └── photo1.jpg
```

Supported image extensions:

- JPG
- JPEG
- PNG
- WEBP

Each enrollment image must contain exactly one detectable face.

The directory name is used as the person's identity label. Enrollment images are loaded at application startup.

## Configuration

Environment variables can be set in your shell or copied from `.env.example`. The application does not automatically load a `.env` file.

| Variable | Default | Description |
|---|---|---|
| `FACE_ATTENDANCE_CAMERA_INDEX` | `0` | Webcam device index |
| `FACE_ATTENDANCE_TOLERANCE` | `0.48` | Face match distance threshold |
| `FACE_ATTENDANCE_DETECTION_MODEL` | `hog` | Face detector: `hog` or `cnn` |
| `FACE_ATTENDANCE_KNOWN_FACES` | `data/known_faces` | Enrollment image directory |
| `FACE_ATTENDANCE_DATA_DIR` | OS-specific | Application data directory override |
| `FACE_ATTENDANCE_CSV` | OS-specific | Attendance CSV file override |
| `FACE_ATTENDANCE_WINDOW_NAME` | `Face Attendance AI` | OpenCV window title |

### Platform-specific data directory

- Windows: `%LOCALAPPDATA%\FaceAttendanceAI`
- macOS: `~/Library/Application Support/FaceAttendanceAI`
- Linux: `$XDG_DATA_HOME/FaceAttendanceAI` or `~/.local/share/FaceAttendanceAI`

Attendance data is stored under the application data directory by default.

### Example configuration

macOS/Linux:

```bash
export FACE_ATTENDANCE_CAMERA_INDEX=0
export FACE_ATTENDANCE_TOLERANCE=0.48
export FACE_ATTENDANCE_KNOWN_FACES="$PWD/data/known_faces"
python -m app.main
```

Windows PowerShell:

```powershell
$env:FACE_ATTENDANCE_CAMERA_INDEX="0"
$env:FACE_ATTENDANCE_TOLERANCE="0.48"
$env:FACE_ATTENDANCE_KNOWN_FACES="$PWD\data\known_faces"
python -m app.main
```

## Run the Application

Activate your virtual environment, ensure enrollment images are present, and execute:

```bash
python -m app.main
```

The application opens the webcam and displays recognized faces. A known identity must be detected in five consecutive frames before attendance is triggered. This confirmation count is configurable through the `WebcamRunner` constructor. On macOS, the camera uses the AVFoundation backend.

- Green box: known identity
- Red box: unknown identity
- Press `Q` to quit

Attendance is written to CSV. A person's attendance is recorded once per session by the webcam runner, while the attendance recorder prevents duplicate daily entries.

## Run Tests

```bash
python -m pytest -q
```

## Run Quality Checks

```bash
python -m ruff check app tests
python -m compileall -q app tests
python -m pip check
git diff --check
```

Or use the project verification script:

```bash
bash scripts/verify.sh
```

## Privacy and Responsible Use

Facial recognition uses biometric data. Obtain informed consent before enrolling individuals or recording attendance.

- Store enrollment photographs securely.
- Restrict access to attendance records.
- Do not publish personal enrollment photographs or real attendance records.
- Use synthetic or consented demo data for public demonstrations.
- Follow applicable privacy, institutional, and legal requirements.

## Limitations

- Recognition accuracy depends on lighting, camera quality, image quality, pose, and the configured tolerance.
- False matches and missed detections are possible.
- HOG detection is generally more CPU-friendly; CNN detection may require additional computational resources.
- Native dependency installation and webcam access vary by operating system.
- CI test success does not replace physical webcam testing.

## Project Status

Portfolio project under active development.

## Author

Ankit Shaw

GitHub: https://github.com/ankitshaw7003
