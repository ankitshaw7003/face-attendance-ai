"""Tests for webcam recognition-to-attendance integration."""

from unittest.mock import Mock

import numpy as np

from app.camera.webcam_runner import WebcamRunner
from app.recognition.engine import FaceDetection, FaceMatch, FaceRecognitionEngine


class FakeCapture:
    def __init__(self, frames):
        self.frames = list(frames)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


def make_detection(name, is_known):
    return FaceDetection(
        top=10,
        right=50,
        bottom=50,
        left=10,
        match=FaceMatch(name=name, distance=0.2, is_known=is_known),
    )


def setup_runner(monkeypatch, detections_per_frame, callback, confirmation_frames=5):
    frames = [
        np.zeros((100, 100, 3), dtype=np.uint8)
        for _ in detections_per_frame
    ]
    capture = FakeCapture(frames)

    engine = Mock(spec=FaceRecognitionEngine)
    engine.recognize_frame.side_effect = detections_per_frame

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

    runner = WebcamRunner(
        engine=engine,
        capture_factory=lambda _: capture,
        attendance_callback=callback,
        confirmation_frames=confirmation_frames,
    )

    return runner, capture


def test_known_identity_is_recorded_once_per_session(monkeypatch):
    detection = make_detection("Ankit Shaw", True)
    callback = Mock(return_value=True)

    runner, capture = setup_runner(
        monkeypatch,
        [[detection] for _ in range(7)],
        callback,
    )

    assert runner.run(max_frames=7) == 7
    callback.assert_called_once_with("Ankit Shaw")
    assert capture.released


def test_unknown_identity_is_never_recorded(monkeypatch):
    detection = make_detection("Unknown", False)
    callback = Mock(return_value=True)

    runner, capture = setup_runner(
        monkeypatch,
        [[detection] for _ in range(7)],
        callback,
    )

    assert runner.run(max_frames=7) == 7
    callback.assert_not_called()
    assert capture.released


def test_different_known_people_are_recorded(monkeypatch):
    ankit = make_detection("Ankit Shaw", True)
    rahul = make_detection("Rahul Das", True)
    callback = Mock(return_value=True)

    runner, capture = setup_runner(
        monkeypatch,
        [[ankit, rahul] for _ in range(5)],
        callback,
    )

    assert runner.run(max_frames=5) == 5
    assert callback.call_count == 2
    callback.assert_any_call("Ankit Shaw")
    callback.assert_any_call("Rahul Das")
    assert capture.released


def test_identity_streak_resets_when_identity_disappears(monkeypatch):
    ankit = make_detection("Ankit Shaw", True)
    callback = Mock(return_value=True)

    runner, capture = setup_runner(
        monkeypatch,
        [[ankit], [ankit], [], [ankit], [ankit], [ankit], [ankit], [ankit]],
        callback,
    )

    assert runner.run(max_frames=8) == 8
    callback.assert_called_once_with("Ankit Shaw")
    assert capture.released


def test_unknown_face_does_not_block_known_person_confirmation(monkeypatch):
    ankit = make_detection("Ankit Shaw", True)
    unknown = make_detection("Unknown", False)
    callback = Mock(return_value=True)

    runner, capture = setup_runner(
        monkeypatch,
        [[ankit, unknown] for _ in range(5)],
        callback,
    )

    assert runner.run(max_frames=5) == 5
    callback.assert_called_once_with("Ankit Shaw")
    assert capture.released


def test_callback_failure_still_releases_camera(monkeypatch):
    detection = make_detection("Ankit Shaw", True)
    callback = Mock(side_effect=OSError("CSV write failed"))

    runner, capture = setup_runner(
        monkeypatch,
        [[detection] for _ in range(5)],
        callback,
    )

    try:
        runner.run(max_frames=5)
    except OSError as error:
        assert str(error) == "CSV write failed"
    else:
        raise AssertionError("Expected attendance callback failure.")

    assert capture.released
