"""Reliable face encoding, enrollment, and identity matching."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import face_recognition
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ENCODING_DIMENSION = 128


@dataclass(frozen=True, slots=True)
class KnownIdentity:
    """A registered person's name and facial feature vector."""

    name: str
    encoding: np.ndarray


@dataclass(frozen=True, slots=True)
class FaceMatch:
    """Identity result for one detected face."""

    name: str
    distance: float
    is_known: bool


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """Detected face coordinates paired with an identity result."""

    top: int
    right: int
    bottom: int
    left: int
    match: FaceMatch


class FaceRecognitionEngine:
    """Load registered faces and identify faces in RGB images."""

    def __init__(
        self,
        tolerance: float = 0.48,
        detection_model: str = "hog",
    ) -> None:
        if not 0.0 < tolerance <= 1.0:
            raise ValueError("Tolerance must be between 0 and 1.")

        if detection_model not in {"hog", "cnn"}:
            raise ValueError("Detection model must be 'hog' or 'cnn'.")

        self.tolerance = tolerance
        self.detection_model = detection_model
        self.known_identities: list[KnownIdentity] = []

    @staticmethod
    def _validate_encoding(encoding: np.ndarray) -> np.ndarray:
        """Return a valid 128-dimensional encoding as a float vector."""

        vector = np.asarray(encoding, dtype=np.float64)

        if vector.shape != (ENCODING_DIMENSION,):
            raise ValueError(
                f"Expected a {ENCODING_DIMENSION}-dimensional encoding; "
                f"received shape {vector.shape}."
            )

        if not np.isfinite(vector).all():
            raise ValueError("Face encoding contains non-finite values.")

        return vector

    @staticmethod
    def _read_rgb_image(image_path: Path) -> np.ndarray:
        """Read an image from disk and convert OpenCV BGR to RGB."""

        import cv2

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError(f"Unable to decode image: {image_path}")

        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def enroll_image(self, name: str, image_path: Path) -> KnownIdentity:
        """Encode exactly one face from an enrollment image."""

        if not name.strip():
            raise ValueError("Identity name cannot be empty.")

        rgb_image = self._read_rgb_image(Path(image_path))
        encodings = face_recognition.face_encodings(rgb_image)

        if len(encodings) != 1:
            raise ValueError(
                f"Enrollment image must contain exactly one face; "
                f"found {len(encodings)} in {image_path}."
            )

        identity = KnownIdentity(
            name=name.strip(),
            encoding=self._validate_encoding(encodings[0]),
        )

        return identity

    def load_known_faces(self, directory: Path) -> int:
        """Load identities from data/known_faces/<person>/*.image files.

        Existing identities are replaced only after a complete successful
        loading pass, preventing partial enrollment after a failure.

        An existing empty directory is a valid preview-only configuration.
        The camera can run and classify detected people as Unknown until
        enrollment images are added.
        """

        root = Path(directory).expanduser()

        if not root.is_dir():
            raise FileNotFoundError(f"Known-face directory does not exist: {root}")

        staged_identities: list[KnownIdentity] = []

        person_directories = sorted(
            path for path in root.iterdir() if path.is_dir()
        )

        for person_directory in person_directories:
            person_name = person_directory.name.strip()

            image_files = sorted(
                path
                for path in person_directory.iterdir()
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )

            for image_path in image_files:
                identity = self.enroll_image(person_name, image_path)
                staged_identities.append(identity)

        self.known_identities = staged_identities

        if not staged_identities:
            logger.warning(
                "No enrollment images found in %s. "
                "Starting in preview-only mode; detected faces will be Unknown.",
                root,
            )
            return 0

        logger.info(
            "Loaded %d enrollment image(s) from %s.",
            len(staged_identities),
            root,
        )

        return len(staged_identities)

    def identify(self, face_encoding: np.ndarray) -> FaceMatch:
        """Match one encoding against enrolled identities."""

        candidate = self._validate_encoding(face_encoding)

        if not self.known_identities:
            return FaceMatch(
                name="Unknown",
                distance=1.0,
                is_known=False,
            )

        known_encodings = np.asarray(
            [identity.encoding for identity in self.known_identities],
            dtype=np.float64,
        )

        distances = face_recognition.face_distance(
            known_encodings,
            candidate,
        )

        best_index = int(np.argmin(distances))
        best_distance = float(distances[best_index])

        is_known = best_distance <= self.tolerance

        return FaceMatch(
            name=(
                self.known_identities[best_index].name
                if is_known
                else "Unknown"
            ),
            distance=best_distance,
            is_known=is_known,
        )

    def recognize_frame(
        self,
        rgb_frame: np.ndarray,
    ) -> list[FaceDetection]:
        """Detect and identify faces in one RGB camera frame."""

        frame = np.asarray(rgb_frame)

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Frame must be an RGB image with 3 channels.")

        if frame.dtype != np.uint8:
            raise ValueError("Frame must use uint8 pixel values.")

        locations = face_recognition.face_locations(
            frame,
            model=self.detection_model,
        )

        encodings = face_recognition.face_encodings(
            frame,
            known_face_locations=locations,
        )

        detections: list[FaceDetection] = []

        for location, encoding in zip(locations, encodings):
            top, right, bottom, left = location

            detections.append(
                FaceDetection(
                    top=int(top),
                    right=int(right),
                    bottom=int(bottom),
                    left=int(left),
                    match=self.identify(encoding),
                )
            )

        return detections
