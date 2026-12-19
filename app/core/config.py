"""Validated application configuration and portable data directory handling."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_NAME = "FaceAttendanceAI"


def get_user_data_dir() -> Path:
    """Return a platform-appropriate writable application data directory."""

    override = os.getenv("FACE_ATTENDANCE_DATA_DIR")

    if override and override.strip():
        return Path(override).expanduser().resolve()

    if sys.platform == "win32":
        base = os.getenv("LOCALAPPDATA") or os.getenv("APPDATA")
        if base:
            return (Path(base) / APP_NAME).resolve()
        return (Path.home() / "AppData" / "Local" / APP_NAME).resolve()

    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / APP_NAME).resolve()

    base = os.getenv("XDG_DATA_HOME")
    if base and base.strip():
        return (Path(base).expanduser() / APP_NAME).resolve()

    return (Path.home() / ".local" / "share" / APP_NAME).resolve()


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Validated runtime configuration for Face Attendance AI."""

    known_faces_dir: Path
    camera_index: int = 0
    tolerance: float = 0.48
    detection_model: str = "hog"
    window_name: str = "Face Attendance AI"
    data_dir: Path | None = None
    attendance_csv_path: Path | None = None

    def __post_init__(self) -> None:
        if self.camera_index < 0:
            raise ValueError("Camera index cannot be negative.")

        if not 0.0 < self.tolerance <= 1.0:
            raise ValueError("Tolerance must be between 0 and 1.")

        if self.detection_model not in {"hog", "cnn"}:
            raise ValueError("Detection model must be 'hog' or 'cnn'.")

        if not self.window_name.strip():
            raise ValueError("Window name cannot be empty.")

        if self.data_dir is None:
            object.__setattr__(self, "data_dir", get_user_data_dir())

        if self.attendance_csv_path is None:
            object.__setattr__(
                self,
                "attendance_csv_path",
                self.data_dir / "attendance" / "attendance.csv",
            )

    @classmethod
    def from_environment(cls) -> AppConfig:
        """Build configuration from environment variables with clear errors."""

        try:
            camera_index = int(os.getenv("FACE_ATTENDANCE_CAMERA_INDEX", "0"))
        except ValueError as error:
            raise ValueError(
                "FACE_ATTENDANCE_CAMERA_INDEX must be a non-negative integer."
            ) from error

        try:
            tolerance = float(os.getenv("FACE_ATTENDANCE_TOLERANCE", "0.48"))
        except ValueError as error:
            raise ValueError(
                "FACE_ATTENDANCE_TOLERANCE must be a number between 0 and 1."
            ) from error

        known_faces_dir = Path(
            os.getenv(
                "FACE_ATTENDANCE_KNOWN_FACES",
                str(PROJECT_ROOT / "data" / "known_faces"),
            )
        ).expanduser()

        data_dir = get_user_data_dir()

        attendance_override = os.getenv("FACE_ATTENDANCE_CSV")
        attendance_csv_path = (
            Path(attendance_override).expanduser()
            if attendance_override and attendance_override.strip()
            else data_dir / "attendance" / "attendance.csv"
        )

        detection_model = os.getenv(
            "FACE_ATTENDANCE_DETECTION_MODEL",
            "hog",
        ).strip().lower()

        window_name = os.getenv(
            "FACE_ATTENDANCE_WINDOW_NAME",
            "Face Attendance AI",
        ).strip() or "Face Attendance AI"

        return cls(
            known_faces_dir=known_faces_dir,
            camera_index=camera_index,
            tolerance=tolerance,
            detection_model=detection_model,
            window_name=window_name,
            data_dir=data_dir,
            attendance_csv_path=attendance_csv_path,
        )
