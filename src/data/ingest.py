"""Stream station-year measurements from the source ZIP into a sorted Parquet file."""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator
from zipfile import BadZipFile, ZipFile, ZipInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .inspect_archive import (
        DEFAULT_ARCHIVE,
        STATION_CSV_PATTERN,
        is_station_year_csv,
    )
else:
    from inspect_archive import (
        DEFAULT_ARCHIVE,
        STATION_CSV_PATTERN,
        is_station_year_csv,
    )


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "hourly_observations.parquet"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "ingestion_quality_report.json"
DEFAULT_CHUNK_SIZE = 50_000
MISSING_VALUE_TOKENS = {"", "na", "n/a", "nan", "null", "none"}


class IngestionError(Exception):
    """Raised when an archive cannot be safely ingested."""


@dataclass(frozen=True)
class StationMetadata:
    """Filename-derived identity and source-year metadata."""

    station_id: str
    station_name: str
    agency: str
    source_year: int


def parse_station_metadata(member_name: str | Path) -> StationMetadata:
    """Extract station identity and source year from a documented archive path."""
    path = PurePosixPath(str(member_name))
    if not is_station_year_csv(path):
        raise ValueError(f"Not a station-year CSV path: {member_name}")

    match = STATION_CSV_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Filename does not match the station-year pattern: {member_name}")
    return StationMetadata(
        station_id=match.group("station_id"),
        station_name=match.group("station_name"),
        agency=match.group("agency"),
        source_year=int(path.parts[0]),
    )


def parse_timestamps(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Preserve source Timestamp text and add a parsed datetime column."""
    result = frame.copy()
    result["Timestamp"] = result["Timestamp"].astype("string")
    result["timestamp"] = pd.to_datetime(result["Timestamp"], errors="coerce")
    invalid_count = int(result["timestamp"].isna().sum())
    return result, invalid_count


def convert_measurements(
    frame: pd.DataFrame, measurement_columns: list[str]
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """Convert measurement columns to floats and count missing/invalid source values."""
    result = frame.copy()
    missing_counts: dict[str, int] = {}
    invalid_counts: dict[str, int] = {}

    for column in measurement_columns:
        raw_values = result[column].astype("string")
        normalized = raw_values.str.strip().str.casefold()
        missing_mask = normalized.isin(MISSING_VALUE_TOKENS)
        numeric_values = pd.to_numeric(raw_values.mask(missing_mask), errors="coerce")
        missing_counts[column] = int(missing_mask.sum())
        invalid_counts[column] = int((~missing_mask & numeric_values.isna()).sum())
        result[column] = numeric_values.astype("float64")

    return result, missing_counts, invalid_counts


def count_duplicate_station_timestamps(frame: pd.DataFrame) -> int:
    """Count duplicate valid station/timestamp rows without removing them."""
    valid = frame.dropna(subset=["timestamp"])
    return int(valid.duplicated(subset=["station_id", "timestamp"]).sum())


def read_member_header(archive: ZipFile, member: ZipInfo) -> list[str] | None:
    """Read only the header record of one station-year member."""
    with archive.open(member) as binary_stream:
        with io.TextIOWrapper(
            binary_stream, encoding="utf-8-sig", newline=""
        ) as text_stream:
            return next(csv.reader(text_stream), None)


def read_member_chunks(
    archive: ZipFile, member: ZipInfo, chunk_size: int
) -> Iterator[pd.DataFrame]:
    """Yield pandas chunks from a ZIP member without extracting it."""
    with archive.open(member) as binary_stream:
        text_stream = io.TextIOWrapper(
            binary_stream, encoding="utf-8-sig", newline=""
        )
        with pd.read_csv(
            text_stream,
            chunksize=chunk_size,
            dtype="string",
            keep_default_na=False,
            na_filter=False,
        ) as reader:
            yield from reader


def parquet_schema(measurement_columns: list[str]) -> pa.Schema:
    """Build a stable Arrow schema, including for all-header-only archives."""
    fields = [
        pa.field("station_id", pa.string()),
        pa.field("station_name", pa.string()),
        pa.field("agency", pa.string()),
        pa.field("source_year", pa.int32()),
        pa.field("Timestamp", pa.string()),
        pa.field("timestamp", pa.timestamp("ns")),
    ]
    fields.extend(pa.field(column, pa.float64()) for column in measurement_columns)
    return pa.schema(fields)


def _temporary_file(destination: Path) -> Path:
    """Create a named temporary file beside its destination for atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as stream:
        return Path(stream.name)


def _station_year_members(archive: ZipFile) -> list[tuple[ZipInfo, StationMetadata]]:
    """Discover station-year CSV members and sort by station ID and source year."""
    found: list[tuple[ZipInfo, StationMetadata]] = []
    for member in archive.infolist():
        if member.is_dir() or not is_station_year_csv(PurePosixPath(member.filename)):
            continue
        found.append((member, parse_station_metadata(member.filename)))
    return sorted(
        found,
        key=lambda item: (
            int(item[1].station_id),
            item[1].source_year,
            item[0].filename,
        ),
    )


def ingest_archive(
    archive_path: Path = DEFAULT_ARCHIVE,
    output_path: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, object]:
    """Ingest measurement files to Parquet and write an ingestion quality report."""
    archive_path = Path(archive_path)
    output_path = Path(output_path)
    report_path = Path(report_path)
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive does not exist or is not a file: {archive_path}")

    try:
        archive = ZipFile(archive_path)
    except (BadZipFile, OSError) as error:
        raise IngestionError(f"Cannot open ZIP archive {archive_path}: {error}") from error

    output_temp = _temporary_file(output_path)
    report_temp: Path | None = None
    writer: pq.ParquetWriter | None = None
    completed = False

    try:
        with archive:
            station_members = _station_year_members(archive)
            discovered_count = len(station_members)
            if not station_members:
                raise IngestionError("The archive contains no station-year CSV files.")

            expected_header: list[str] | None = None
            measurement_columns: list[str] = []
            schema: pa.Schema | None = None
            processed_files = 0
            skipped_files = 0
            skipped_reasons: Counter[str] = Counter()
            total_rows = 0
            invalid_timestamp_count = 0
            duplicate_count = 0
            missing_counts: Counter[str] = Counter()
            invalid_numeric_counts: Counter[str] = Counter()
            year_counts: Counter[int] = Counter()
            station_counts: Counter[tuple[str, str, str]] = Counter()
            station_ids: set[str] = set()
            earliest_timestamp: pd.Timestamp | None = None
            latest_timestamp: pd.Timestamp | None = None
            last_timestamp_by_station: dict[str, pd.Timestamp] = {}
            last_duplicate_timestamp_by_station: dict[str, pd.Timestamp] = {}

            for file_index, (member, metadata) in enumerate(station_members, start=1):
                LOGGER.debug(
                    "Inspecting station-year file %d/%d: %s",
                    file_index,
                    discovered_count,
                    member.filename,
                )
                if member.file_size == 0:
                    skipped_files += 1
                    skipped_reasons["zero_byte"] += 1
                    continue

                header = read_member_header(archive, member)
                if not header:
                    skipped_files += 1
                    skipped_reasons["no_header"] += 1
                    LOGGER.warning("Skipping file without a header: %s", member.filename)
                    continue
                if "Timestamp" not in header:
                    raise IngestionError(
                        f"Station-year CSV has no Timestamp column: {member.filename}"
                    )
                if len(header) != len(set(header)):
                    raise IngestionError(
                        f"Station-year CSV has duplicate header names: {member.filename}"
                    )
                if expected_header is None:
                    expected_header = header
                    measurement_columns = [column for column in header if column != "Timestamp"]
                    schema = parquet_schema(measurement_columns)
                    writer = pq.ParquetWriter(output_temp, schema, compression="snappy")
                elif header != expected_header:
                    raise IngestionError(
                        f"Header mismatch in {member.filename}; expected "
                        f"{expected_header}, received {header}"
                    )

                file_chunks: list[pd.DataFrame] = []
                for raw_chunk in read_member_chunks(archive, member, chunk_size):
                    if raw_chunk.empty:
                        continue
                    if list(raw_chunk.columns) != expected_header:
                        raise IngestionError(
                            f"Parsed columns do not match the CSV header in {member.filename}"
                        )

                    chunk, invalid_timestamps = parse_timestamps(raw_chunk)
                    invalid_timestamp_count += invalid_timestamps
                    chunk, chunk_missing, chunk_invalid = convert_measurements(
                        chunk, measurement_columns
                    )
                    missing_counts.update(chunk_missing)
                    invalid_numeric_counts.update(chunk_invalid)
                    file_chunks.append(chunk)

                if file_chunks:
                    chunk = pd.concat(file_chunks, ignore_index=True)
                    chunk["station_id"] = pd.Series(
                        metadata.station_id, index=chunk.index, dtype="string"
                    )
                    chunk["station_name"] = pd.Series(
                        metadata.station_name, index=chunk.index, dtype="string"
                    )
                    chunk["agency"] = pd.Series(
                        metadata.agency, index=chunk.index, dtype="string"
                    )
                    chunk["source_year"] = metadata.source_year
                    column_order = [
                        "station_id",
                        "station_name",
                        "agency",
                        "source_year",
                        "Timestamp",
                        "timestamp",
                        *measurement_columns,
                    ]
                    chunk = chunk[column_order].sort_values(
                        "timestamp", kind="stable", na_position="last"
                    )
                    valid_timestamps = chunk.loc[
                        chunk["timestamp"].notna(), "timestamp"
                    ]
                    if not valid_timestamps.empty:
                        first_timestamp = valid_timestamps.iloc[0]
                        previous_timestamp = last_timestamp_by_station.get(
                            metadata.station_id
                        )
                        if (
                            previous_timestamp is not None
                            and first_timestamp < previous_timestamp
                        ):
                            raise IngestionError(
                                "Timestamp order regressed between station-year files "
                                f"for station {metadata.station_id}: {member.filename}"
                            )
                        previous_duplicate_timestamp = (
                            last_duplicate_timestamp_by_station.get(metadata.station_id)
                        )
                        if first_timestamp == previous_duplicate_timestamp:
                            duplicate_count += 1
                        duplicate_count += count_duplicate_station_timestamps(chunk)
                        last_timestamp_by_station[metadata.station_id] = (
                            valid_timestamps.iloc[-1]
                        )
                        last_duplicate_timestamp_by_station[metadata.station_id] = (
                            valid_timestamps.iloc[-1]
                        )
                        chunk_min = valid_timestamps.min()
                        chunk_max = valid_timestamps.max()
                        earliest_timestamp = (
                            chunk_min
                            if earliest_timestamp is None
                            else min(earliest_timestamp, chunk_min)
                        )
                        latest_timestamp = (
                            chunk_max
                            if latest_timestamp is None
                            else max(latest_timestamp, chunk_max)
                        )

                    row_count = len(chunk)
                    total_rows += row_count
                    year_counts[metadata.source_year] += row_count
                    station_counts[
                        (
                            metadata.station_id,
                            metadata.station_name,
                            metadata.agency,
                        )
                    ] += row_count
                    station_ids.add(metadata.station_id)

                    if writer is None or schema is None:
                        raise IngestionError("Could not initialize the Parquet output schema.")
                    table = pa.Table.from_pandas(
                        chunk, schema=schema, preserve_index=False, safe=False
                    )
                    writer.write_table(table)
                    processed_files += 1
                else:
                    skipped_files += 1
                    skipped_reasons["header_only"] += 1

                if file_index % 25 == 0 or file_index == discovered_count:
                    LOGGER.info(
                        "Finished %d/%d station-year files (%d rows so far)",
                        file_index,
                        discovered_count,
                        total_rows,
                    )

            if schema is None:
                raise IngestionError(
                    "No usable station-year CSV header was found; cannot create Parquet schema."
                )
            if writer is None:
                writer = pq.ParquetWriter(output_temp, schema, compression="snappy")
            writer.close()
            writer = None

        station_observation_counts = [
            {
                "station_id": station_id,
                "station_name": station_name,
                "agency": agency,
                "observation_count": count,
            }
            for (station_id, station_name, agency), count in sorted(station_counts.items())
        ]
        quality_report: dict[str, object] = {
            "archive": str(archive_path),
            "output": str(output_path),
            "station_year_files_discovered": discovered_count,
            "station_year_files_processed": processed_files,
            "station_year_files_skipped_no_observations": skipped_files,
            "files_skipped_by_reason": dict(sorted(skipped_reasons.items())),
            "rows_ingested": total_rows,
            "unique_stations": len(station_ids),
            "unique_station_ids": sorted(station_ids, key=int),
            "date_range": {
                "start": earliest_timestamp.isoformat() if earliest_timestamp is not None else None,
                "end": latest_timestamp.isoformat() if latest_timestamp is not None else None,
            },
            "duplicate_station_timestamp_count": duplicate_count,
            "invalid_timestamp_count": invalid_timestamp_count,
            "missing_value_counts": {
                column: missing_counts[column] for column in measurement_columns
            },
            "invalid_numeric_conversion_counts": {
                column: invalid_numeric_counts[column] for column in measurement_columns
            },
            "per_year_observation_counts": {
                str(year): year_counts[year] for year in sorted(year_counts)
            },
            "per_station_observation_counts": station_observation_counts,
            "measurement_columns": measurement_columns,
            "missing_value_tokens": sorted(MISSING_VALUE_TOKENS),
            "timestamp_source_column_preserved": "Timestamp",
            "parsed_timestamp_column": "timestamp",
            "duplicate_rows_retained": True,
        }
        report_temp = _temporary_file(report_path)
        with report_temp.open("w", encoding="utf-8") as stream:
            json.dump(quality_report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")

        os.replace(output_temp, output_path)
        os.replace(report_temp, report_path)
        completed = True
        LOGGER.info(
            "Ingestion complete: %d rows from %d files; output=%s report=%s",
            total_rows,
            processed_files,
            output_path,
            report_path,
        )
        return quality_report
    finally:
        if writer is not None:
            writer.close()
        if not completed:
            output_temp.unlink(missing_ok=True)
            if report_temp is not None:
                report_temp.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the ingestion pipeline."""
    parser = argparse.ArgumentParser(
        description="Stream station-year CSVs from the CPCB ZIP into a Parquet dataset."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--quality-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
        help=f"Rows per pandas chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be greater than zero")
    return args


def main() -> int:
    """Run the CLI pipeline and report failures with a nonzero status."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    try:
        ingest_archive(
            archive_path=args.archive,
            output_path=args.output,
            report_path=args.quality_report,
            chunk_size=args.chunk_size,
        )
    except (FileNotFoundError, OSError, IngestionError, ValueError, BadZipFile) as error:
        LOGGER.error("Ingestion failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
