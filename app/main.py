"""Application entry point for Face Attendance AI."""

from __future__ import annotations

import logging

from app.attendance.recorder import AttendanceRecorder
from app.camera.webcam_runner import WebcamRunner
from app.core.config import PROJECT_ROOT, AppConfig
from app.recognition.engine import FaceRecognitionEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

ATTENDANCE_CSV_PATH = PROJECT_ROOT / "data" / "attendance" / "attendance.csv"


def main() -> int:
    """Load known identities and run webcam recognition with attendance."""

    try:
        config = AppConfig.from_environment()

        logger.info("Starting Face Attendance AI")
        logger.info("Loading registered faces from: %s", config.known_faces_dir)

        engine = FaceRecognitionEngine(
            tolerance=config.tolerance,
            detection_model=config.detection_model,
        )

        identity_count = engine.load_known_faces(config.known_faces_dir)

        logger.info("Successfully loaded %d enrollment image(s).", identity_count)

        recorder = AttendanceRecorder(ATTENDANCE_CSV_PATH)
        logger.info("Attendance CSV: %s", ATTENDANCE_CSV_PATH)

        def record_attendance(name: str) -> bool:
            recorded = recorder.record(name)

            if recorded:
                logger.info("Attendance recorded for %s", name)
            else:
                logger.info("Attendance already recorded today for %s", name)

            return recorded

        runner = WebcamRunner(
            engine=engine,
            camera_index=config.camera_index,
            window_name=config.window_name,
            attendance_callback=record_attendance,
        )

        logger.info("Starting webcam. Press Q to exit.")

        processed_frames = runner.run()

        logger.info(
            "Application stopped after processing %d frame(s).",
            processed_frames,
        )

        return 0

    except (ValueError, FileNotFoundError, RuntimeError) as error:
        logger.error("Application startup or runtime failure: %s", error)
        return 1

    except KeyboardInterrupt:
        logger.info("Application interrupted by user.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
