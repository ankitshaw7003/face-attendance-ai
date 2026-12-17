"""Application configuration and environment variable handling."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Validated runtime configuration for Face Attendance AI."""

    known_faces_dir: Path
    camera_index: int = 0
    tolerance: float = 0.48
    detection_model: str = "hog"
    window_name: str = "Face Attendance AI"

    def __post_init__(self) -> None:
        if self.camera_index < 0:
            raise ValueError("Camera index cannot be negative.")

        if not 0.0 < self.tolerance <= 1.0:
            raise ValueError("Tolerance must be between 0 and 1.")

        if self.detection_model not in {"hog", "cnn"}:
            raise ValueError("Detection model must be 'hog' or 'cnn'.")

    @classmethod
    def from_environment(cls) -> AppConfig:
        """Build configuration from environment variables."""

        known_faces_dir = Path(
            os.getenv(
                "FACE_ATTENDANCE_KNOWN_FACES",
                str(PROJECT_ROOT / "data" / "known_faces"),
            )
        ).expanduser()

        camera_index = int(os.getenv("FACE_ATTENDANCE_CAMERA_INDEX", "0"))

        tolerance = float(os.getenv("FACE_ATTENDANCE_TOLERANCE", "0.48"))

        detection_model = (
            os.getenv(
                "FACE_ATTENDANCE_DETECTION_MODEL",
                "hog",
            )
            .strip()
            .lower()
        )

        window_name = os.getenv(
            "FACE_ATTENDANCE_WINDOW_NAME",
            "Face Attendance AI",
        ).strip()

        return cls(
            known_faces_dir=known_faces_dir,
            camera_index=camera_index,
            tolerance=tolerance,
            detection_model=detection_model,
            window_name=window_name or "Face Attendance AI",
        )
