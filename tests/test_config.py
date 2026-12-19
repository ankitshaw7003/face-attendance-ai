"""Tests for application configuration and portable storage paths."""

from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT, AppConfig, get_user_data_dir


def test_default_configuration_uses_project_dataset():
    config = AppConfig.from_environment()

    assert config.known_faces_dir == PROJECT_ROOT / "data" / "known_faces"
    assert config.camera_index == 0
    assert config.tolerance == 0.48
    assert config.detection_model == "hog"
    assert config.attendance_csv_path == (
        config.data_dir / "attendance" / "attendance.csv"
    )


def test_environment_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("FACE_ATTENDANCE_KNOWN_FACES", str(tmp_path / "registered"))
    monkeypatch.setenv("FACE_ATTENDANCE_CAMERA_INDEX", "1")
    monkeypatch.setenv("FACE_ATTENDANCE_TOLERANCE", "0.55")
    monkeypatch.setenv("FACE_ATTENDANCE_DETECTION_MODEL", "CNN")
    monkeypatch.setenv("FACE_ATTENDANCE_WINDOW_NAME", "Test Window")
    monkeypatch.setenv("FACE_ATTENDANCE_DATA_DIR", str(tmp_path / "appdata"))
    monkeypatch.setenv("FACE_ATTENDANCE_CSV", str(tmp_path / "custom.csv"))

    config = AppConfig.from_environment()

    assert config.known_faces_dir == tmp_path / "registered"
    assert config.camera_index == 1
    assert config.tolerance == 0.55
    assert config.detection_model == "cnn"
    assert config.window_name == "Test Window"
    assert config.data_dir == (tmp_path / "appdata").resolve()
    assert config.attendance_csv_path == tmp_path / "custom.csv"


def test_data_dir_environment_override(monkeypatch, tmp_path):
    target = tmp_path / "custom-data"
    monkeypatch.setenv("FACE_ATTENDANCE_DATA_DIR", str(target))

    assert get_user_data_dir() == target.resolve()


def test_windows_data_dir_uses_local_app_data(monkeypatch):
    monkeypatch.delenv("FACE_ATTENDANCE_DATA_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", "C:/Users/Test/AppData/Local")
    monkeypatch.setattr("app.core.config.sys.platform", "win32")

    result = get_user_data_dir()

    assert result == Path("C:/Users/Test/AppData/Local/FaceAttendanceAI").resolve()


def test_macos_data_dir_uses_application_support(monkeypatch):
    monkeypatch.delenv("FACE_ATTENDANCE_DATA_DIR", raising=False)
    monkeypatch.setattr("app.core.config.sys.platform", "darwin")

    result = get_user_data_dir()

    assert result == (
        Path.home() / "Library" / "Application Support" / "FaceAttendanceAI"
    ).resolve()


def test_linux_data_dir_uses_xdg_data_home(monkeypatch, tmp_path):
    monkeypatch.delenv("FACE_ATTENDANCE_DATA_DIR", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr("app.core.config.sys.platform", "linux")

    assert get_user_data_dir() == (
        tmp_path / "xdg" / "FaceAttendanceAI"
    ).resolve()


def test_linux_data_dir_uses_default_when_xdg_missing(monkeypatch):
    monkeypatch.delenv("FACE_ATTENDANCE_DATA_DIR", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr("app.core.config.sys.platform", "linux")

    assert get_user_data_dir() == (
        Path.home() / ".local" / "share" / "FaceAttendanceAI"
    ).resolve()


def test_invalid_camera_index_is_rejected():
    with pytest.raises(ValueError, match="Camera index cannot be negative"):
        AppConfig(known_faces_dir=Path("faces"), camera_index=-1)


def test_invalid_camera_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("FACE_ATTENDANCE_CAMERA_INDEX", "invalid")

    with pytest.raises(ValueError, match="must be a non-negative integer"):
        AppConfig.from_environment()


def test_invalid_tolerance_is_rejected():
    with pytest.raises(ValueError, match="Tolerance must be between 0 and 1"):
        AppConfig(known_faces_dir=Path("faces"), tolerance=0.0)


def test_invalid_tolerance_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("FACE_ATTENDANCE_TOLERANCE", "invalid")

    with pytest.raises(ValueError, match="must be a number"):
        AppConfig.from_environment()


def test_invalid_detection_model_is_rejected():
    with pytest.raises(ValueError, match="Detection model must be 'hog' or 'cnn'"):
        AppConfig(known_faces_dir=Path("faces"), detection_model="invalid")


def test_empty_window_name_is_rejected():
    with pytest.raises(ValueError, match="Window name cannot be empty"):
        AppConfig(known_faces_dir=Path("faces"), window_name="   ")
