"""Tests for application configuration."""

from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT, AppConfig


def test_default_configuration_uses_project_dataset():
    config = AppConfig.from_environment()

    assert config.known_faces_dir == PROJECT_ROOT / "data" / "known_faces"
    assert config.camera_index == 0
    assert config.tolerance == 0.48
    assert config.detection_model == "hog"


def test_environment_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "FACE_ATTENDANCE_KNOWN_FACES",
        str(tmp_path / "registered"),
    )
    monkeypatch.setenv("FACE_ATTENDANCE_CAMERA_INDEX", "1")
    monkeypatch.setenv("FACE_ATTENDANCE_TOLERANCE", "0.55")
    monkeypatch.setenv("FACE_ATTENDANCE_DETECTION_MODEL", "CNN")
    monkeypatch.setenv("FACE_ATTENDANCE_WINDOW_NAME", "Test Window")

    config = AppConfig.from_environment()

    assert config.known_faces_dir == tmp_path / "registered"
    assert config.camera_index == 1
    assert config.tolerance == 0.55
    assert config.detection_model == "cnn"
    assert config.window_name == "Test Window"


def test_invalid_camera_index_is_rejected():
    with pytest.raises(ValueError, match="Camera index cannot be negative"):
        AppConfig(known_faces_dir=Path("faces"), camera_index=-1)


def test_invalid_tolerance_is_rejected():
    with pytest.raises(ValueError, match="Tolerance must be between 0 and 1"):
        AppConfig(known_faces_dir=Path("faces"), tolerance=0.0)


def test_invalid_detection_model_is_rejected():
    with pytest.raises(ValueError, match="Detection model must be 'hog' or 'cnn'"):
        AppConfig(known_faces_dir=Path("faces"), detection_model="invalid")
