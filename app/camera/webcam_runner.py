"""Reliable real-time webcam capture, recognition, and attendance callbacks."""

from __future__ import annotations

import logging
from collections.abc import Callable

import cv2
import numpy as np

from app.recognition.engine import FaceRecognitionEngine

logger = logging.getLogger(__name__)

KNOWN_COLOR = (0, 200, 0)
UNKNOWN_COLOR = (0, 0, 220)
AttendanceCallback = Callable[[str], bool]


class WebcamRunner:
    """Capture webcam frames and display recognized faces."""

    def __init__(
        self,
        engine: FaceRecognitionEngine,
        camera_index: int = 0,
        window_name: str = "Face Attendance AI",
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
        attendance_callback: AttendanceCallback | None = None,
    ) -> None:
        if camera_index < 0:
            raise ValueError("Camera index cannot be negative.")

        if not window_name.strip():
            raise ValueError("Window name cannot be empty.")

        self.engine = engine
        self.camera_index = camera_index
        self.window_name = window_name
        self.capture_factory = capture_factory or cv2.VideoCapture
        self.attendance_callback = attendance_callback

    @staticmethod
    def _draw_detection(frame: np.ndarray, detection) -> None:
        """Draw a color-coded bounding box and identity label."""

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

        try:
            capture = self.capture_factory(self.camera_index)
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
                    "camera permissions, and whether another application "
                    "is using the camera."
                )

            logger.info("Webcam device %d opened successfully", self.camera_index)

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
                    break

                try:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                except cv2.error as error:
                    logger.error("Failed to convert webcam frame to RGB: %s", error)
                    raise RuntimeError("Webcam frame color conversion failed.") from error

                detections = self.engine.recognize_frame(rgb_frame)

                for detection in detections:
                    self._draw_detection(frame, detection)

                    if (
                        detection.match.is_known
                        and self.attendance_callback is not None
                    ):
                        identity_key = detection.match.name.strip().casefold()

                        if identity_key and identity_key not in recorded_this_session:
                            # Preserve callback exceptions: attendance storage
                            # failures must remain visible to the application.
                            self.attendance_callback(detection.match.name)
                            recorded_this_session.add(identity_key)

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
