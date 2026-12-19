"""Unit tests for face enrollment and identity matching."""

import numpy as np
import pytest

from app.recognition.engine import (
    ENCODING_DIMENSION,
    FaceRecognitionEngine,
    KnownIdentity,
)


@pytest.fixture
def engine() -> FaceRecognitionEngine:
    return FaceRecognitionEngine(tolerance=0.48)


def test_engine_rejects_invalid_tolerance() -> None:
    with pytest.raises(ValueError):
        FaceRecognitionEngine(tolerance=0.0)

    with pytest.raises(ValueError):
        FaceRecognitionEngine(tolerance=1.1)


def test_engine_rejects_invalid_detection_model() -> None:
    with pytest.raises(ValueError):
        FaceRecognitionEngine(detection_model="invalid")


def test_encoding_validation_accepts_128_dimensions(
    engine: FaceRecognitionEngine,
) -> None:
    encoding = np.zeros(ENCODING_DIMENSION)

    validated = engine._validate_encoding(encoding)

    assert validated.shape == (128,)
    assert validated.dtype == np.float64


def test_encoding_validation_rejects_wrong_dimensions(
    engine: FaceRecognitionEngine,
) -> None:
    with pytest.raises(ValueError):
        engine._validate_encoding(np.zeros(64))


def test_encoding_validation_rejects_nan(
    engine: FaceRecognitionEngine,
) -> None:
    encoding = np.zeros(128)
    encoding[0] = np.nan

    with pytest.raises(ValueError):
        engine._validate_encoding(encoding)


def test_empty_database_returns_unknown(
    engine: FaceRecognitionEngine,
) -> None:
    result = engine.identify(np.zeros(128))

    assert result.name == "Unknown"
    assert result.is_known is False


def test_matching_encoding_returns_known_identity(
    engine: FaceRecognitionEngine,
) -> None:
    reference = np.zeros(128)

    engine.known_identities = [
        KnownIdentity(name="Alice", encoding=reference)
    ]

    result = engine.identify(reference)

    assert result.name == "Alice"
    assert result.is_known is True
    assert result.distance == pytest.approx(0.0)


def test_distant_encoding_returns_unknown(
    engine: FaceRecognitionEngine,
) -> None:
    reference = np.zeros(128)
    candidate = np.ones(128)

    engine.known_identities = [
        KnownIdentity(name="Alice", encoding=reference)
    ]

    result = engine.identify(candidate)

    assert result.name == "Unknown"
    assert result.is_known is False
    assert result.distance > engine.tolerance


def test_rgb_frame_validation_rejects_grayscale(
    engine: FaceRecognitionEngine,
) -> None:
    with pytest.raises(ValueError):
        engine.recognize_frame(np.zeros((100, 100), dtype=np.uint8))


def test_rgb_frame_validation_rejects_float_pixels(
    engine: FaceRecognitionEngine,
) -> None:
    with pytest.raises(ValueError):
        engine.recognize_frame(np.zeros((100, 100, 3)))


def test_missing_enrollment_directory_raises(
    engine: FaceRecognitionEngine,
    tmp_path,
) -> None:
    with pytest.raises(FileNotFoundError):
        engine.load_known_faces(tmp_path / "missing")


def test_empty_enrollment_directory_loads_preview_only(
    engine: FaceRecognitionEngine,
    tmp_path,
) -> None:
    enrollment_directory = tmp_path / "known_faces"
    enrollment_directory.mkdir()

    count = engine.load_known_faces(enrollment_directory)

    assert count == 0
    assert engine.known_identities == []

    result = engine.identify(np.zeros(128))

    assert result.name == "Unknown"
    assert result.is_known is False


def test_empty_enrollment_directory_clears_previous_identities(
    engine: FaceRecognitionEngine,
    tmp_path,
) -> None:
    engine.known_identities = [
        KnownIdentity(name="Alice", encoding=np.zeros(128))
    ]

    enrollment_directory = tmp_path / "known_faces"
    enrollment_directory.mkdir()

    count = engine.load_known_faces(enrollment_directory)

    assert count == 0
    assert engine.known_identities == []
