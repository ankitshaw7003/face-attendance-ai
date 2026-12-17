"""Tests for daily attendance recording and CSV persistence."""

import csv
from datetime import date, datetime
from pathlib import Path

import pytest

from app.attendance.recorder import CSV_FIELDS, AttendanceRecorder


@pytest.fixture
def recorder(tmp_path: Path) -> AttendanceRecorder:
    return AttendanceRecorder(tmp_path / "attendance" / "records.csv")


def test_first_attendance_creates_csv_and_records_timestamp(recorder):
    event_time = datetime(2026, 12, 17, 9, 30, 15)

    result = recorder.record("Ankit Shaw", event_time)

    assert result is True
    assert recorder.csv_path.exists()

    with recorder.csv_path.open(
        newline="",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert reader.fieldnames == list(CSV_FIELDS)
    assert len(rows) == 1
    assert rows[0]["name"] == "Ankit Shaw"
    assert rows[0]["date"] == "2026-12-17"
    assert rows[0]["time"] == "09:30:15"
    assert rows[0]["timestamp"] == "2026-12-17T09:30:15"


def test_duplicate_attendance_is_rejected_for_same_day(recorder):
    first_time = datetime(2026, 12, 17, 9, 0, 0)
    second_time = datetime(2026, 12, 17, 11, 0, 0)

    assert recorder.record("Ankit Shaw", first_time) is True
    assert recorder.record("Ankit Shaw", second_time) is False

    entries = recorder.get_attendance_for_date(date(2026, 12, 17))

    assert len(entries) == 1
    assert entries[0]["time"] == "09:00:00"


def test_name_matching_is_case_insensitive(recorder):
    event_time = datetime(2026, 12, 17, 9, 0, 0)

    assert recorder.record("Ankit Shaw", event_time) is True
    assert recorder.record("ankit shaw", event_time) is False


def test_same_person_can_be_recorded_on_another_day(recorder):
    day_one = datetime(2026, 12, 17, 9, 0, 0)
    day_two = datetime(2026, 12, 18, 9, 0, 0)

    assert recorder.record("Ankit Shaw", day_one) is True
    assert recorder.record("Ankit Shaw", day_two) is True

    assert len(recorder.get_attendance_for_date(date(2026, 12, 17))) == 1
    assert len(recorder.get_attendance_for_date(date(2026, 12, 18))) == 1


def test_different_people_can_be_recorded_same_day(recorder):
    event_time = datetime(2026, 12, 17, 9, 0, 0)

    assert recorder.record("Ankit Shaw", event_time) is True
    assert recorder.record("Rahul Das", event_time) is True

    entries = recorder.get_attendance_for_date(date(2026, 12, 17))

    assert len(entries) == 2


@pytest.mark.parametrize("name", ["", "   ", "Unknown", "unknown"])
def test_invalid_or_unknown_name_is_rejected(recorder, name):
    with pytest.raises(ValueError):
        recorder.record(name)


def test_existing_csv_entries_are_preserved(recorder):
    first_time = datetime(2026, 12, 17, 9, 0, 0)
    second_time = datetime(2026, 12, 17, 10, 0, 0)

    recorder.record("Ankit Shaw", first_time)
    recorder.record("Rahul Das", second_time)

    entries = recorder.get_attendance_for_date(date(2026, 12, 17))

    assert {entry["name"] for entry in entries} == {
        "Ankit Shaw",
        "Rahul Das",
    }


def test_missing_attendance_file_returns_empty_list(recorder):
    assert recorder.get_attendance_for_date(date(2026, 12, 17)) == []


def test_malformed_csv_header_is_rejected(recorder):
    recorder.csv_path.parent.mkdir(parents=True)
    recorder.csv_path.write_text(
        "person,day\nAnkit Shaw,2026-12-17\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid attendance CSV header"):
        recorder.record(
            "Rahul Das",
            datetime(2026, 12, 17, 10, 0, 0),
        )


def test_malformed_csv_row_is_rejected(recorder):
    recorder.csv_path.parent.mkdir(parents=True)
    recorder.csv_path.write_text(
        "name,date,time,timestamp\nAnkit Shaw,2026-12-17,,\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Malformed attendance row"):
        recorder.record(
            "Rahul Das",
            datetime(2026, 12, 17, 10, 0, 0),
        )
