"""Daily attendance recording with timestamped CSV persistence."""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path

CSV_FIELDS = ("name", "date", "time", "timestamp")


class AttendanceRecorder:
    """Record each identity at most once per calendar day."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = Path(csv_path).expanduser()

    @staticmethod
    def _validate_name(name: str) -> str:
        """Validate and normalize an identity name."""

        normalized_name = name.strip()

        if not normalized_name:
            raise ValueError("Attendance name cannot be empty.")

        if normalized_name.casefold() == "unknown":
            raise ValueError("Unknown identities cannot be recorded.")

        return normalized_name

    def _ensure_file(self) -> None:
        """Create the CSV file with a header if it does not exist."""

        self.csv_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.csv_path.exists():
            with self.csv_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=CSV_FIELDS,
                )
                writer.writeheader()

    def _read_entries(self) -> list[dict[str, str]]:
        """Read and validate existing attendance entries."""

        with self.csv_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            reader = csv.DictReader(file)

            if reader.fieldnames != list(CSV_FIELDS):
                raise ValueError(f"Invalid attendance CSV header in {self.csv_path}.")

            entries = []

            for row in reader:
                if not all(row.get(field) for field in CSV_FIELDS):
                    raise ValueError(f"Malformed attendance row in {self.csv_path}.")

                entries.append(row)

        return entries

    def record(
        self,
        name: str,
        timestamp: datetime | None = None,
    ) -> bool:
        """Record attendance once per name and date.

        Returns True when a new entry is written.
        Returns False when the identity was already recorded that day.
        """

        normalized_name = self._validate_name(name)
        event_time = timestamp or datetime.now()

        self._ensure_file()

        entries = self._read_entries()

        event_date = event_time.date().isoformat()
        normalized_key = normalized_name.casefold()

        for entry in entries:
            if (
                entry["name"].strip().casefold() == normalized_key
                and entry["date"] == event_date
            ):
                return False

        new_entry = {
            "name": normalized_name,
            "date": event_date,
            "time": event_time.strftime("%H:%M:%S"),
            "timestamp": event_time.isoformat(timespec="seconds"),
        }

        with self.csv_path.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDS,
            )
            writer.writerow(new_entry)

        return True

    def get_attendance_for_date(
        self,
        target_date: date | None = None,
    ) -> list[dict[str, str]]:
        """Return all attendance entries for the requested date."""

        if not self.csv_path.exists():
            return []

        entries = self._read_entries()
        selected_date = (target_date or date.today()).isoformat()

        return [entry for entry in entries if entry["date"] == selected_date]
