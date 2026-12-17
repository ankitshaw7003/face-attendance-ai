"""Unit tests for webcam lifecycle and frame processing."""

from unittest.mock import Mock

import numpy as np
import pytest

from app.camera.webcam_runner import WebcamRunner
from app.recognition.engine import FaceRecognitionEngine


class FakeCapture:
    """Minimal camera substitute for deterministic unit tests."""

    def __init__(self, frames, opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.frames:
            return False, None

        return True, self.frames.pop(0)

    def release(self):
        self.released = True


@pytest.fixture
def fake_frame():
    return np.zeros((100, 100, 3), dtype=np.uint8)


def test_runner_processes_frames_and_releases_camera(
    monkeypatch,
    fake_frame,
):
    capture = FakeCapture([fake_frame, fake_frame])
    engine = Mock(spec=FaceRecognitionEngine)
    engine.recognize_frame.return_value = []

    runner = WebcamRunner(
        engine=engine,
        capture_factory=lambda _: capture,
    )

    monkeypatch.setattr(
        "app.camera.webcam_runner.cv2.cvtColor",
        lambda frame, _: frame,
    )
    monkeypatch.setattr(
        "app.camera.webcam_runner.cv2.imshow",
        lambda *_: None,
    )
    monkeypatch.setattr(
        "app.camera.webcam_runner.cv2.waitKey",
        lambda _: -1,
    )
    monkeypatch.setattr(
        "app.camera.webcam_runner.cv2.destroyWindow",
        lambda _: None,
    )

    result = runner.run(max_frames=2)

    assert result == 2
    assert engine.recognize_frame.call_count == 2
    assert capture.released


def test_runner_releases_camera_when_camera_is_unavailable():
    capture = FakeCapture([], opened=False)

    runner = WebcamRunner(
        engine=Mock(spec=FaceRecognitionEngine),
        capture_factory=lambda _: capture,
    )

    with pytest.raises(RuntimeError, match="Unable to open webcam"):
        runner.run()

    assert capture.released


def test_runner_stops_when_camera_read_fails(
    monkeypatch,
    fake_frame,
):
    capture = FakeCapture([fake_frame])
    engine = Mock(spec=FaceRecognitionEngine)
    engine.recognize_frame.return_value = []

    runner = WebcamRunner(
        engine=engine,
        capture_factory=lambda _: capture,
    )

    monkeypatch.setattr(
        "app.camera.webcam_runner.cv2.cvtColor",
        lambda frame, _: frame,
    )
    monkeypatch.setattr(
        "app.camera.webcam_runner.cv2.imshow",
        lambda *_: None,
    )
    monkeypatch.setattr(
        "app.camera.webcam_runner.cv2.waitKey",
        lambda _: -1,
    )
    monkeypatch.setattr(
        "app.camera.webcam_runner.cv2.destroyWindow",
        lambda _: None,
    )

    assert runner.run() == 1
    assert capture.released


def test_runner_rejects_invalid_frame_limit():
    runner = WebcamRunner(
        engine=Mock(spec=FaceRecognitionEngine),
        capture_factory=lambda _: FakeCapture([]),
    )

    with pytest.raises(ValueError, match="max_frames must be positive"):
        runner.run(max_frames=0)


def test_runner_rejects_negative_camera_index():
    with pytest.raises(ValueError, match="Camera index cannot be negative"):
        WebcamRunner(
            engine=Mock(spec=FaceRecognitionEngine),
            camera_index=-1,
        )
