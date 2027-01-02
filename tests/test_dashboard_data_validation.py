from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.dashboard.data_validation import (
    API_COLUMNS,
    CSVValidationError,
    available_forecast_dates,
    dataset_quality_summary,
    prepare_prediction_payload,
    validate_uploaded_csv,
)


def csv_content(
    *,
    timestamp_header: str = "timestamp",
    timestamp: str = "2024-01-01T23:00:00+05:30",
    extra: str = "",
) -> bytes:
    headers = [
        "station_id",
        "station_name",
        "agency",
        timestamp_header,
        *API_COLUMNS[4:11],
    ]
    row = ["station-1", "Central Station", "CPCB", timestamp, *("1" for _ in range(7))]
    if extra:
        headers.append(extra)
        row.append("unused")
    return (",".join(headers) + "\n" + ",".join(row) + "\n").encode()


def test_csv_validation_maps_source_timestamp_and_preserves_measurements():
    dataset = validate_uploaded_csv(csv_content(timestamp_header="Timestamp"), "sample.csv")
    assert dataset.frame["timestamp"].iloc[0].tz is not None
    assert dataset.frame["PM2.5 (µg/m³)"].iloc[0] == 1
    assert dataset.frame.attrs["timestamp_header_mapping"]
    assert dataset.frame["AT (°C)"].isna().all()


def test_required_columns_empty_rows_and_timestamps_are_checked():
    with pytest.raises(CSVValidationError, match="empty"):
        validate_uploaded_csv(b"", "empty.csv")
    with pytest.raises(CSVValidationError, match="Missing required columns"):
        validate_uploaded_csv(b"station_id\n123\n", "missing.csv")
    with pytest.raises(CSVValidationError, match="invalid timestamp"):
        validate_uploaded_csv(csv_content(timestamp="not-a-date"), "bad-time.csv")
    with pytest.raises(CSVValidationError, match="no observation rows"):
        validate_uploaded_csv(
            (",".join(csv_content().decode().splitlines()[0].split(",")) + "\n").encode(),
            "header-only.csv",
        )


def test_duplicate_station_timestamps_and_bad_values_are_rejected():
    line = csv_content().decode().splitlines()
    duplicate = ("\n".join([line[0], line[1], line[1]]) + "\n").encode()
    with pytest.raises(CSVValidationError, match="duplicate station/timestamp"):
        validate_uploaded_csv(duplicate, "duplicates.csv")
    bad_measurement = line[1].replace(",1,", ",bad,", 1)
    with pytest.raises(CSVValidationError, match="invalid"):
        validate_uploaded_csv(
            ("\n".join([line[0], bad_measurement]) + "\n").encode(), "bad-value.csv"
        )


def test_unknown_columns_rejected_and_known_cpcb_fields_require_opt_in():
    with pytest.raises(CSVValidationError, match="Unsupported"):
        validate_uploaded_csv(csv_content(extra="other"), "unknown.csv")
    with pytest.raises(CSVValidationError, match="Explicitly choose"):
        validate_uploaded_csv(csv_content(extra="NO (µg/m³)"), "known.csv")
    dataset = validate_uploaded_csv(
        csv_content(extra="NO (µg/m³)"),
        "known.csv",
        ignore_known_unused_columns=True,
    )
    assert dataset.ignored_columns == ("NO (µg/m³)",)


def test_payload_splits_observations_by_origin_date_and_cutoff():
    header = csv_content().decode().splitlines()[0]
    row_template = csv_content().decode().splitlines()[1].split(",")
    rows = []
    for timestamp in (
        "2023-12-31T23:00:00+05:30",
        "2024-01-01T22:00:00+05:30",
        "2024-01-01T23:00:00+05:30",
        "2024-01-01T23:30:00+05:30",
    ):
        row = row_template.copy()
        row[3] = timestamp
        rows.append(",".join(row))
    dataset = validate_uploaded_csv(
        ("\n".join([header, *rows]) + "\n").encode(), "context.csv"
    )
    payload, stats = prepare_prediction_payload(dataset, date(2024, 1, 1))
    assert len(payload["historical_hourly_observations"]) == 1
    assert len(payload["latest_hourly_observations"]) == 2
    assert stats["observations_excluded_outside_request_window"] == 1
    assert payload["latest_hourly_observations"][-1]["timestamp"].endswith("+05:30")


def test_forecast_date_without_pre_cutoff_observations_is_rejected():
    dataset = validate_uploaded_csv(
        csv_content(timestamp="2024-01-01T23:30:00+05:30"), "after-cutoff.csv"
    )
    assert available_forecast_dates(dataset.frame) == [date(2024, 1, 1)]
    with pytest.raises(CSVValidationError, match="by 23:00 IST"):
        prepare_prediction_payload(dataset, date(2024, 1, 1))


def test_upload_byte_and_row_limits_are_enforced():
    with pytest.raises(CSVValidationError, match="file limit"):
        validate_uploaded_csv(csv_content(), "large.csv", max_upload_bytes=10)
    source = csv_content().decode().splitlines()
    with pytest.raises(CSVValidationError, match="more than 1 rows"):
        validate_uploaded_csv(
            ("\n".join([source[0], source[1], source[1]]) + "\n").encode(),
            "many.csv",
            max_rows=1,
        )


def test_quality_summary_distinguishes_missing_from_negative_pollutant_values():
    line = csv_content().decode().splitlines()
    row = line[1].replace(",1,", ",-1,", 1)
    dataset = validate_uploaded_csv(
        ("\n".join([line[0], row]) + "\n").encode(), "negative.csv"
    )
    summary = dataset_quality_summary(dataset.frame)
    assert summary["missingness"]["PM2.5 (µg/m³)"] == 0
    assert summary["invalid_measurements"]["PM2.5 (µg/m³)"] == 1
    assert summary["invalid_measurements"]["AT (°C)"] == 0
    assert dataset.frame["PM2.5 (µg/m³)"].iloc[0] == -1
