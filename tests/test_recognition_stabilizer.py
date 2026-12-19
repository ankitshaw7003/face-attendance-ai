"""Tests for consecutive-frame identity confirmation."""

import pytest

from app.camera.webcam_runner import RecognitionStabilizer


def test_stabilizer_requires_consecutive_frames() -> None:
    stabilizer = RecognitionStabilizer(required_frames=5)

    for _ in range(4):
        assert stabilizer.update("Ankit Shaw") is False

    assert stabilizer.update("Ankit Shaw") is True


def test_stabilizer_resets_on_unknown() -> None:
    stabilizer = RecognitionStabilizer(required_frames=3)

    assert stabilizer.update("Ankit Shaw") is False
    assert stabilizer.update("Ankit Shaw") is False
    assert stabilizer.update(None) is False

    assert stabilizer.consecutive_frames == 0

    assert stabilizer.update("Ankit Shaw") is False
    assert stabilizer.update("Ankit Shaw") is False
    assert stabilizer.update("Ankit Shaw") is True


def test_stabilizer_resets_when_identity_changes() -> None:
    stabilizer = RecognitionStabilizer(required_frames=3)

    assert stabilizer.update("Ankit Shaw") is False
    assert stabilizer.update("Ankit Shaw") is False

    assert stabilizer.update("Alice") is False
    assert stabilizer.consecutive_frames == 1

    assert stabilizer.update("Alice") is False
    assert stabilizer.update("Alice") is True


def test_stabilizer_rejects_zero_confirmation_frames() -> None:
    with pytest.raises(ValueError):
        RecognitionStabilizer(required_frames=0)


def test_stabilizer_rejects_negative_confirmation_frames() -> None:
    with pytest.raises(ValueError):
        RecognitionStabilizer(required_frames=-1)


def test_stabilizer_repeated_identity_stays_confirmed() -> None:
    stabilizer = RecognitionStabilizer(required_frames=2)

    assert stabilizer.update("Ankit Shaw") is False
    assert stabilizer.update("Ankit Shaw") is True
    assert stabilizer.update("Ankit Shaw") is True
