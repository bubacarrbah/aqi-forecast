"""Tests for archive metadata extraction and ingestion quality handling."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.data.ingest import (
    convert_measurements,
    count_duplicate_station_timestamps,
    ingest_archive,
    parse_station_metadata,
    parse_timestamps,
)


def test_parse_station_metadata() -> None:
    metadata = parse_station_metadata(
        "2024/site_301_Anand_Vihar_Delhi_DPCC_1Hr.csv"
    )

    assert metadata.station_id == "301"
    assert metadata.station_name == "Anand_Vihar"
    assert metadata.agency == "DPCC"
    assert metadata.source_year == 2024


def test_convert_measurements_counts_missing_and_invalid_values() -> None:
    frame = pd.DataFrame({"PM2.5 (µg/m³)": ["12.5", "", "NA", "unknown"]})

    converted, missing, invalid = convert_measurements(
        frame, ["PM2.5 (µg/m³)"]
    )

    assert converted["PM2.5 (µg/m³)"].iloc[0] == 12.5
    assert converted["PM2.5 (µg/m³)"].iloc[1:].isna().all()
    assert missing == {"PM2.5 (µg/m³)": 2}
    assert invalid == {"PM2.5 (µg/m³)": 1}
    assert frame["PM2.5 (µg/m³)"].iloc[-1] == "unknown"


def test_parse_timestamps_preserves_source_and_counts_invalid() -> None:
    frame = pd.DataFrame({"Timestamp": ["2024-01-01 00:00:00", "not-a-date"]})

    parsed, invalid_count = parse_timestamps(frame)

    assert parsed["Timestamp"].iloc[0] == "2024-01-01 00:00:00"
    assert parsed["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert pd.isna(parsed["timestamp"].iloc[1])
    assert invalid_count == 1


def test_duplicate_detection_does_not_count_invalid_timestamps() -> None:
    frame = pd.DataFrame(
        {
            "station_id": ["7", "7", "7", "7"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-01 00:00:00",
                    None,
                    "2024-01-01 01:00:00",
                ]
            ),
        }
    )

    assert count_duplicate_station_timestamps(frame) == 1


def _write_station_csv(
    archive: zipfile.ZipFile, member: str, rows: list[list[str]]
) -> None:
    """Write a small station CSV fixture into a test ZIP archive."""
    import io

    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["Timestamp", "PM2.5 (µg/m³)", "NO2 (µg/m³)"])
    writer.writerows(rows)
    archive.writestr(member, text.getvalue())


def test_ingest_skips_empty_files_and_retains_duplicates(tmp_path: Path) -> None:
    archive_path = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_station_csv(
            archive,
            "2024/site_7_Alpha_Delhi_CPCB_1Hr.csv",
            [
                ["2024-01-01 01:00:00", "bad", "3.0"],
                ["2024-01-01 00:00:00", "", "2.0"],
                ["2024-01-01 00:00:00", "1.0", "NA"],
                ["invalid timestamp", "2.0", "4.0"],
            ],
        )
        _write_station_csv(
            archive, "2024/site_8_Beta_Delhi_DPCC_1Hr.csv", []
        )
        archive.writestr("2024/site_9_Gamma_Delhi_DPCC_1Hr.csv", b"")
        archive.writestr("_download_log.csv", "year,station,status\n2024,x,ok\n")
        archive.writestr(
            "STATION_COVERAGE.csv", "year,station_file_count\n2024,3\n"
        )

    output_path = tmp_path / "processed" / "hourly_observations.parquet"
    report_path = tmp_path / "reports" / "quality.json"
    report = ingest_archive(
        archive_path=archive_path,
        output_path=output_path,
        report_path=report_path,
        chunk_size=2,
    )

    assert report["station_year_files_discovered"] == 3
    assert report["station_year_files_processed"] == 1
    assert report["station_year_files_skipped_no_observations"] == 2
    assert report["files_skipped_by_reason"] == {
        "header_only": 1,
        "zero_byte": 1,
    }
    assert report["rows_ingested"] == 4
    assert report["unique_stations"] == 1
    assert report["duplicate_station_timestamp_count"] == 1
    assert report["invalid_timestamp_count"] == 1
    assert report["missing_value_counts"]["PM2.5 (µg/m³)"] == 1
    assert report["invalid_numeric_conversion_counts"]["PM2.5 (µg/m³)"] == 1
    assert json.loads(report_path.read_text(encoding="utf-8")) == report

    result = pq.read_table(output_path).to_pandas()
    assert len(result) == 4
    assert result["station_id"].tolist() == ["7", "7", "7", "7"]
    valid_times = result["timestamp"].dropna()
    assert valid_times.is_monotonic_increasing
