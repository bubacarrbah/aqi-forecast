"""Inspect the Delhi CPCB hourly ZIP archive without extracting its contents."""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile, ZipInfo


STATION_CSV_PATTERN = re.compile(
    r"site_(?P<station_id>\d+)_(?P<station_name>.+)_Delhi_"
    r"(?P<agency>[A-Za-z0-9]+)_1Hr\.csv",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\d{4}")
DOCUMENTATION_NAMES = {
    "data_dictionary.md",
    "readme.md",
    "station_coverage.csv",
}
DEFAULT_ARCHIVE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "delhi_cpcb_hourly_2010_2026.zip"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Inspect archive contents and sample CSV headers without extraction."
    )
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="ZIP archive path (default: data/raw/delhi_cpcb_hourly_2010_2026.zip)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="Maximum number of station CSV headers to inspect (default: 5)",
    )
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be at least 1")
    return args


def is_station_year_csv(path: PurePosixPath) -> bool:
    """Return whether a member has a year directory and station CSV filename."""
    return (
        len(path.parts) == 2
        and YEAR_PATTERN.fullmatch(path.parts[0]) is not None
        and STATION_CSV_PATTERN.fullmatch(path.name) is not None
    )


def read_header(archive: ZipFile, member: ZipInfo) -> list[str]:
    """Read only the first CSV record from a ZIP member."""
    with archive.open(member) as binary_stream:
        with io.TextIOWrapper(binary_stream, encoding="utf-8-sig", newline="") as text_stream:
            return next(csv.reader(text_stream), [])


def inspect_archive(archive_path: Path, sample_size: int) -> int:
    """Print a summary of ZIP members and return a process status code."""
    if not archive_path.is_file():
        print(f"Error: archive does not exist or is not a file: {archive_path}", file=sys.stderr)
        return 1

    try:
        archive = ZipFile(archive_path)
    except (BadZipFile, OSError) as error:
        print(f"Error: cannot open ZIP archive {archive_path}: {error}", file=sys.stderr)
        return 1

    with archive:
        members = archive.infolist()
        files = [member for member in members if not member.is_dir()]
        csv_files = [
            member for member in files
            if PurePosixPath(member.filename).suffix.lower() == ".csv"
        ]
        station_files = [
            member for member in csv_files
            if is_station_year_csv(PurePosixPath(member.filename))
        ]
        documentation = [
            member for member in files
            if PurePosixPath(member.filename).name.lower() in DOCUMENTATION_NAMES
        ]
        empty_files = [member for member in files if member.file_size == 0]
        expected_directories = [
            member for member in members
            if member.is_dir()
            and len(PurePosixPath(member.filename.rstrip("/")).parts) == 1
            and YEAR_PATTERN.fullmatch(
                PurePosixPath(member.filename.rstrip("/")).name
            )
        ]
        unexpected_files = [
            member for member in files
            if member not in station_files and member not in documentation
        ]
        unexpected_directories = [
            member for member in members
            if member.is_dir() and member not in expected_directories
        ]

        years_to_stations: dict[str, set[str]] = defaultdict(set)
        for member in station_files:
            path = PurePosixPath(member.filename)
            match = STATION_CSV_PATTERN.fullmatch(path.name)
            if match is not None:
                years_to_stations[path.parts[0]].add(match.group("station_id"))

        print(f"Archive: {archive_path}")
        print("ZIP opened successfully.")
        print(f"Total files: {len(files)}")
        print(f"CSV files: {len(csv_files)}")
        print(f"Station-year CSV files: {len(station_files)}")

        print("\nDocumentation files:")
        if documentation:
            for member in documentation:
                print(f"  {member.filename}")
        else:
            print("  None found (looked for DATA_DICTIONARY.md and STATION_COVERAGE.csv).")

        print(
            "\nStation-year CSV naming pattern: "
            "YEAR/site_<station_id>_<station_name>_Delhi_<agency>_1Hr.csv"
        )
        print("\nExample CSV paths:")
        examples = station_files[: min(5, len(station_files))]
        if examples:
            for member in examples:
                print(f"  {member.filename}")
        else:
            print("  No station-year CSV files matched the expected pattern.")

        print(f"\nCSV headers (up to {sample_size} station files):")
        if not station_files:
            print("  No station-year CSV files to sample.")
        for member in station_files[:sample_size]:
            try:
                header = read_header(archive, member)
            except (BadZipFile, OSError, UnicodeError, csv.Error, RuntimeError) as error:
                print(f"  {member.filename}: unable to read header: {error}")
                continue
            if header:
                print(f"  {member.filename}: {', '.join(header)}")
            else:
                print(f"  {member.filename}: no header record")

        print("\nYears represented in station-year filenames:")
        if years_to_stations:
            print(f"  {', '.join(sorted(years_to_stations))}")
        else:
            print("  None")
        station_ids = sorted(
            {station_id for ids in years_to_stations.values() for station_id in ids},
            key=int,
        )
        print(f"Station identifiers represented: {', '.join(station_ids) or 'None'}")

        print("\nEmpty files (zero uncompressed bytes):")
        if empty_files:
            for member in empty_files:
                print(f"  {member.filename}")
        else:
            print("  None")

        print("\nUnexpected archive entries:")
        if unexpected_files or unexpected_directories:
            for member in unexpected_files + unexpected_directories:
                print(f"  {member.filename}")
        else:
            print("  None")

    return 0


def main() -> int:
    """Run the archive inspection command."""
    args = parse_args()
    return inspect_archive(args.archive, args.sample_size)


if __name__ == "__main__":
    raise SystemExit(main())
