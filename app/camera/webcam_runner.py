"""Real-time webcam capture, recognition, and optional attendance callbacks."""

from __future__ import annotations

from collections.abc import Callable

import cv2

from app.recognition.engine import FaceRecognitionEngine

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

        self.engine = engine
        self.camera_index = camera_index
        self.window_name = window_name
        self.capture_factory = capture_factory or cv2.VideoCapture
        self.attendance_callback = attendance_callback

    @staticmethod
    def _draw_detection(frame, detection) -> None:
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

    def run(self, max_frames: int | None = None) -> int:
        """Run recognition until Q is pressed or the frame limit is reached."""

        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive.")

        capture = self.capture_factory(self.camera_index)

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open webcam at index {self.camera_index}.")

        processed_frames = 0
        recorded_this_session: set[str] = set()

        try:
            while max_frames is None or processed_frames < max_frames:
                success, frame = capture.read()

                if not success or frame is None:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                detections = self.engine.recognize_frame(rgb_frame)

                for detection in detections:
                    self._draw_detection(frame, detection)

                    if (
                        detection.match.is_known
                        and self.attendance_callback is not None
                    ):
                        identity_key = detection.match.name.strip().casefold()

                        if identity_key and identity_key not in recorded_this_session:
                            self.attendance_callback(detection.match.name)
                            recorded_this_session.add(identity_key)

                cv2.imshow(self.window_name, frame)
                processed_frames += 1

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            capture.release()
            cv2.destroyWindow(self.window_name)

        return processed_frames
