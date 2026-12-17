"""Application entry point for Face Attendance AI."""

from __future__ import annotations

import logging

from app.camera.webcam_runner import WebcamRunner
from app.core.config import AppConfig
from app.recognition.engine import FaceRecognitionEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def main() -> int:
    """Load known identities and start real-time webcam recognition."""

    try:
        config = AppConfig.from_environment()

        logger.info("Starting Face Attendance AI")
        logger.info(
            "Loading registered faces from: %s",
            config.known_faces_dir,
        )

        engine = FaceRecognitionEngine(
            tolerance=config.tolerance,
            detection_model=config.detection_model,
        )

        identity_count = engine.load_known_faces(
            config.known_faces_dir
        )

        logger.info(
            "Successfully loaded %d enrollment image(s).",
            identity_count,
        )

        runner = WebcamRunner(
            engine=engine,
            camera_index=config.camera_index,
            window_name=config.window_name,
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
