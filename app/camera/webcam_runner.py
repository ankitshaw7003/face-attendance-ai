"""Reliable real-time webcam capture, stable recognition, and attendance."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable

import cv2
import numpy as np

from app.recognition.engine import FaceDetection, FaceRecognitionEngine

logger = logging.getLogger(__name__)

KNOWN_COLOR = (0, 200, 0)
UNKNOWN_COLOR = (0, 0, 220)

AttendanceCallback = Callable[[str], bool]


def open_camera(camera_index: int) -> cv2.VideoCapture:
    """Open a camera using the native macOS AVFoundation backend."""

    if sys.platform == "darwin":
        logger.info("Using macOS AVFoundation camera backend")
        return cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)

    return cv2.VideoCapture(camera_index)


class RecognitionStabilizer:
    """Require consecutive matching observations per identity."""

    def __init__(self, required_frames: int = 5) -> None:
        if required_frames < 1:
            raise ValueError("Required confirmation frames must be positive.")

        self.required_frames = required_frames
        self._consecutive_frames: dict[str, int] = {}

    @property
    def consecutive_frames(self) -> int:
        """Return the highest current identity confirmation streak."""

        return max(self._consecutive_frames.values(), default=0)

    def progress_for(self, identity_name: str) -> int:
        """Return the current confirmation streak for one identity."""

        return self._consecutive_frames.get(identity_name, 0)

    def reset(self, identity_name: str | None = None) -> None:
        """Reset one identity or all tracked identities."""

        if identity_name is None:
            self._consecutive_frames.clear()
        else:
            self._consecutive_frames.pop(identity_name, None)

    def update_many(self, identity_names: set[str]) -> set[str]:
        """Update independent streaks and return identities now confirmed."""

        normalized_names = {
            name.strip()
            for name in identity_names
            if isinstance(name, str) and name.strip()
        }

        for tracked_name in list(self._consecutive_frames):
            if tracked_name not in normalized_names:
                self.reset(tracked_name)

        confirmed_names: set[str] = set()

        for name in normalized_names:
            self._consecutive_frames[name] = (
                self._consecutive_frames.get(name, 0) + 1
            )

            if self._consecutive_frames[name] >= self.required_frames:
                confirmed_names.add(name)

        return confirmed_names

    def update(self, identity_name: str | None) -> bool:
        """Compatibility interface for confirming a single identity."""

        if identity_name is None or not identity_name.strip():
            self.reset()
            return False

        confirmed = self.update_many({identity_name})
        return identity_name.strip() in confirmed


class WebcamRunner:
    """Capture webcam frames and confirm identities before attendance."""

    def __init__(
        self,
        engine: FaceRecognitionEngine,
        camera_index: int = 0,
        window_name: str = "Face Attendance AI",
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
        attendance_callback: AttendanceCallback | None = None,
        confirmation_frames: int = 5,
    ) -> None:
        if camera_index < 0:
            raise ValueError("Camera index cannot be negative.")

        if not window_name.strip():
            raise ValueError("Window name cannot be empty.")

        self.engine = engine
        self.camera_index = camera_index
        self.window_name = window_name
        self.capture_factory = capture_factory
        self.attendance_callback = attendance_callback
        self.stabilizer = RecognitionStabilizer(confirmation_frames)

    @staticmethod
    def _draw_detection(frame: np.ndarray, detection: FaceDetection) -> None:
        """Draw identity and recognition confidence."""

        color = KNOWN_COLOR if detection.match.is_known else UNKNOWN_COLOR

        cv2.rectangle(
            frame,
            (detection.left, detection.top),
            (detection.right, detection.bottom),
            color,
            2,
        )

        label = f"{detection.match.name} ({detection.match.distance:.2f})"
        label_y = max(detection.top - 10, 20)

        cv2.putText(
            frame,
            label,
            (detection.left, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    def _cleanup_window(self) -> None:
        """Attempt to close the display window without masking other errors."""

        try:
            cv2.destroyWindow(self.window_name)
        except cv2.error as error:
            logger.debug(
                "OpenCV window cleanup skipped for '%s': %s",
                self.window_name,
                error,
            )

    def run(self, max_frames: int | None = None) -> int:
        """Run recognition until Q is pressed or the frame limit is reached."""

        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive.")

        logger.info("Opening webcam device at index %d", self.camera_index)

        factory = self.capture_factory or open_camera

        try:
            capture = factory(self.camera_index)
        except (cv2.error, OSError) as error:
            raise RuntimeError(
                f"Unable to initialize webcam at index {self.camera_index}: {error}"
            ) from error

        if capture is None:
            raise RuntimeError(
                f"Webcam factory returned no capture for index {self.camera_index}."
            )

        try:
            if not capture.isOpened():
                backend_name = "unknown"

                try:
                    backend_name = capture.getBackendName()
                except (cv2.error, AttributeError):
                    pass

                raise RuntimeError(
                    f"Unable to open webcam at index {self.camera_index}. "
                    f"Backend: {backend_name}. Check device availability, "
                    f"camera permissions, and whether another application "
                    f"is using the camera."
                )

            logger.info("Webcam device %d opened successfully", self.camera_index)
            logger.info(
                "Recognition confirmation configured for %d consecutive frames",
                self.stabilizer.required_frames,
            )

            processed_frames = 0
            recorded_this_session: set[str] = set()

            while max_frames is None or processed_frames < max_frames:
                success, frame = capture.read()

                if not success or frame is None:
                    logger.warning(
                        "Webcam frame read failed after %d processed frame(s). "
                        "Stopping capture.",
                        processed_frames,
                    )
                    self.stabilizer.reset()
                    break

                if (
                    not isinstance(frame, np.ndarray)
                    or frame.ndim != 3
                    or frame.shape[2] != 3
                    or frame.size == 0
                ):
                    logger.warning(
                        "Webcam returned an invalid frame after %d processed "
                        "frame(s). Stopping capture.",
                        processed_frames,
                    )
                    self.stabilizer.reset()
                    break

                try:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                except cv2.error as error:
                    logger.error("Failed to convert webcam frame to RGB: %s", error)
                    raise RuntimeError("Webcam frame color conversion failed.") from error

                detections = self.engine.recognize_frame(rgb_frame)

                known_names = {
                    detection.match.name.strip()
                    for detection in detections
                    if detection.match.is_known
                    and isinstance(detection.match.name, str)
                    and detection.match.name.strip()
                }

                confirmed_names = self.stabilizer.update_many(known_names)

                for candidate_name in sorted(confirmed_names):
                    identity_key = candidate_name.casefold()

                    if (
                        self.attendance_callback is not None
                        and identity_key not in recorded_this_session
                    ):
                        self.attendance_callback(candidate_name)
                        recorded_this_session.add(identity_key)

                for detection in detections:
                    self._draw_detection(frame, detection)

                if self.stabilizer.consecutive_frames:
                    progress = (
                        f"Recognition confirmation: "
                        f"{self.stabilizer.consecutive_frames}/"
                        f"{self.stabilizer.required_frames}"
                    )
                    cv2.putText(
                        frame,
                        progress,
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        KNOWN_COLOR,
                        2,
                        cv2.LINE_AA,
                    )

                try:
                    cv2.imshow(self.window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as error:
                    logger.error("OpenCV camera display failed: %s", error)
                    raise RuntimeError("Webcam display failed.") from error

                processed_frames += 1

                if key == ord("q"):
                    logger.info("Webcam stopped by user.")
                    break

            logger.info("Webcam run completed: %d frame(s) processed", processed_frames)
            return processed_frames

        finally:
            try:
                capture.release()
                logger.info("Webcam device %d released", self.camera_index)
            except (cv2.error, OSError) as error:
                logger.warning("Failed to release webcam device: %s", error)

            self._cleanup_window()
