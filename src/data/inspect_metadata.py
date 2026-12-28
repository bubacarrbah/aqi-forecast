"""Inspect archive metadata and stream basic checks over station-year CSVs."""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import textwrap
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile, ZipInfo

if __package__:
    from .inspect_archive import DEFAULT_ARCHIVE, is_station_year_csv
else:
    from inspect_archive import DEFAULT_ARCHIVE, is_station_year_csv


METADATA_CSV_NAMES = {"station_coverage.csv", "_download_log.csv"}
README_FILE_COUNT_PATTERN = re.compile(
    r"There are\s+([\d,]+)\s+station-year files", re.IGNORECASE
)
COVERAGE_COLUMN_DESCRIPTIONS = {
    "year": "Calendar year for the listed coverage.",
    "station_file_count": "Number of station-year measurement files present for that year.",
    "coverage_note": "Text note describing the coverage represented by the row.",
}
DOWNLOAD_COLUMN_DESCRIPTIONS = {
    "timestamp": "When the download attempt was recorded.",
    "year": "Year associated with the requested station data.",
    "station": "Source station label used for the download.",
    "status": "Download result, such as ok or not_found.",
    "size_bytes": "Downloaded file size in bytes (zero for not_found entries).",
}


@dataclass
class StationFileStats:
    """Streaming results for one station-year CSV."""

    path: str
    year: str
    status: str
    observation_rows: int = 0
    header: list[str] | None = None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Summarize ZIP metadata and stream checks over station-year CSVs."
    )
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="ZIP archive path (default: data/raw/delhi_cpcb_hourly_2010_2026.zip)",
    )
    parser.add_argument(
        "--show-files",
        action="store_true",
        help="Print the observation-row count and status for every station-year CSV.",
    )
    args = parser.parse_args()
    return args


def member_by_name(members: list[ZipInfo], name: str) -> ZipInfo | None:
    """Find an archive member by case-insensitive basename."""
    matches = [
        member
        for member in members
        if PurePosixPath(member.filename).name.lower() == name.lower()
        and not member.is_dir()
    ]
    return matches[0] if matches else None


def read_small_text(archive: ZipFile, member: ZipInfo) -> str:
    """Read one small documentation member as UTF-8 text."""
    with archive.open(member) as stream:
        return stream.read().decode("utf-8-sig")


def markdown_table_rows(text: str) -> list[list[str]]:
    """Return non-separator Markdown table rows as trimmed cell values."""
    rows: list[list[str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(cells)
    return rows


def markdown_section_paragraph(text: str, section_title: str) -> str:
    """Extract the first prose paragraph under a Markdown section heading."""
    lines = text.splitlines()
    start = None
    heading_level = 0
    target = section_title.casefold()
    for index, line in enumerate(lines):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match and match.group(2).casefold() == target:
            start = index + 1
            heading_level = len(match.group(1))
            break
    if start is None:
        return ""

    paragraph: list[str] = []
    for line in lines[start:]:
        heading = re.match(r"^(#{1,6})\s+", line)
        if heading and len(heading.group(1)) <= heading_level:
            break
        stripped = line.strip()
        if not stripped:
            if paragraph:
                break
            continue
        if stripped.startswith(("|", "-", "```")):
            if paragraph:
                break
            continue
        paragraph.append(stripped)
    return " ".join(paragraph)


def summarize_data_dictionary(text: str) -> None:
    """Print a compact summary of the data dictionary and filename fields."""
    measurement_section = text.split("## Filename fields", maxsplit=1)[0]
    rows = markdown_table_rows(measurement_section)
    data_rows = [
        row for row in rows[1:]
        if len(row) >= 3 and row[0].strip("`").casefold() != "filename component"
    ]
    measurement_fields = [
        row[0].strip("`")
        for row in data_rows
        if row[0].strip("`").casefold() != "filename component"
    ]
    print("\nDATA_DICTIONARY.md summary:")
    print(
        f"  {len(measurement_fields)} documented columns "
        f"({sum(name.casefold() != 'timestamp' for name in measurement_fields)} "
        "measurement fields plus timestamp); units are included in source-export labels."
    )
    if measurement_fields:
        print(f"  Columns: {', '.join(measurement_fields)}")

    filename_section = markdown_section_paragraph(text, "Filename fields")
    example = re.search(r"Example:\s*`([^`]+)`", text)
    if example:
        print(f"  Filename example: {example.group(1)}")
        example_path = PurePosixPath(example.group(1))
        print(
            "  Example matches the station-year filename pattern: "
            f"{is_station_year_csv(example_path)}"
        )
    if filename_section:
        print(f"  Filename fields are documented in a separate table.")


def summarize_readme(text: str) -> int | None:
    """Print key README paragraphs and return its stated station-year total."""
    print("\nREADME.md summary:")
    for title, label in (
        ("Overview", "Overview"),
        ("Coverage and an important limitation", "Coverage caveat"),
        ("Provenance", "Provenance"),
        ("Caveats", "Caveat"),
    ):
        paragraph = markdown_section_paragraph(text, title)
        if paragraph:
            print(f"  {label}: {textwrap.shorten(paragraph, width=260, placeholder='…')}")
    match = README_FILE_COUNT_PATTERN.search(text)
    return int(match.group(1).replace(",", "")) if match else None


def inspect_coverage(
    archive: ZipFile,
    member: ZipInfo | None,
    actual_by_year: Counter[str],
) -> tuple[dict[str, int], list[str]]:
    """Read and summarize the small station coverage metadata table."""
    warnings: list[str] = []
    coverage_by_year: dict[str, int] = {}
    if member is None:
        return coverage_by_year, ["STATION_COVERAGE.csv is missing."]

    try:
        with archive.open(member) as binary_stream:
            text_stream = io.TextIOWrapper(binary_stream, encoding="utf-8-sig", newline="")
            reader = csv.DictReader(text_stream)
            fields = reader.fieldnames or []
            print(f"\nSTATION_COVERAGE.csv columns: {', '.join(fields) or '(no header)'}")
            for field in fields:
                meaning = COVERAGE_COLUMN_DESCRIPTIONS.get(
                    field, "No description is defined by this inspector."
                )
                print(f"  {field}: {meaning}")

            required = {"year", "station_file_count"}
            if not required.issubset(fields):
                warnings.append(
                    "STATION_COVERAGE.csv is missing required columns: "
                    + ", ".join(sorted(required - set(fields)))
                )
            for row in reader:
                year = (row.get("year") or "").strip()
                try:
                    count = int(row.get("station_file_count", ""))
                except (TypeError, ValueError):
                    warnings.append(f"Coverage row has an invalid file count for year {year!r}.")
                    continue
                if year in coverage_by_year:
                    warnings.append(f"STATION_COVERAGE.csv has duplicate year {year}.")
                coverage_by_year[year] = count
                note = (row.get("coverage_note") or "").strip()
                suffix = f" — {note}" if note else ""
                print(f"  {year}: {count} station-year files{suffix}")
    except (BadZipFile, OSError, UnicodeError, csv.Error, RuntimeError) as error:
        warnings.append(f"Could not read STATION_COVERAGE.csv: {error}")
        return coverage_by_year, warnings

    print("  Coverage count comparison (metadata vs archive):")
    for year in sorted(set(coverage_by_year) | set(actual_by_year)):
        expected = coverage_by_year.get(year)
        actual = actual_by_year.get(year, 0)
        expected_label = "not listed" if expected is None else str(expected)
        print(f"    {year}: {expected_label} vs {actual}")
        if expected is not None and expected != actual:
            warnings.append(
                f"Coverage count mismatch for {year}: metadata {expected}, archive {actual}."
            )
        elif expected is None:
            warnings.append(f"Archive year {year} is absent from STATION_COVERAGE.csv.")
    return coverage_by_year, warnings


def summarize_download_log(
    archive: ZipFile,
    member: ZipInfo | None,
    station_members: dict[tuple[str, str], ZipInfo],
) -> list[str]:
    """Stream the download log and compare successful records to archive files."""
    warnings: list[str] = []
    if member is None:
        return ["_download_log.csv is missing."]

    status_counts: Counter[str] = Counter()
    year_counts: Counter[str] = Counter()
    status_bytes: Counter[str] = Counter()
    successful_keys: Counter[tuple[str, str]] = Counter()
    size_mismatches: list[str] = []
    timestamps: list[str] = []
    invalid_sizes = 0
    row_count = 0
    try:
        with archive.open(member) as binary_stream:
            text_stream = io.TextIOWrapper(binary_stream, encoding="utf-8-sig", newline="")
            reader = csv.DictReader(text_stream)
            fields = reader.fieldnames or []
            print(f"\n_download_log.csv columns: {', '.join(fields) or '(no header)'}")
            for field in fields:
                meaning = DOWNLOAD_COLUMN_DESCRIPTIONS.get(
                    field, "No description is defined by this inspector."
                )
                print(f"  {field}: {meaning}")
            for row in reader:
                row_count += 1
                year = (row.get("year") or "").strip()
                status = (row.get("status") or "").strip()
                station = (row.get("station") or "").strip()
                status_counts[status] += 1
                year_counts[year] += 1
                timestamp = (row.get("timestamp") or "").strip()
                if timestamp:
                    timestamps.append(timestamp)
                try:
                    size = int(row.get("size_bytes", ""))
                    status_bytes[status] += size
                except (TypeError, ValueError):
                    invalid_sizes += 1
                    size = None

                if status.casefold() == "ok":
                    key = (year, station)
                    successful_keys[key] += 1
                    member_info = station_members.get(key)
                    if member_info is None:
                        warnings.append(
                            f"Successful download-log entry has no matching archive file: "
                            f"{year}/{station}."
                        )
                    elif size is not None and size != member_info.file_size:
                        size_mismatches.append(
                            f"{year}/{station}: log {size} bytes, archive "
                            f"{member_info.file_size} bytes"
                        )
    except (BadZipFile, OSError, UnicodeError, csv.Error, RuntimeError) as error:
        warnings.append(f"Could not read _download_log.csv: {error}")
        return warnings

    print(f"  Records: {row_count}")
    print(
        "  Status counts: "
        + (", ".join(f"{key or '(blank)'}={status_counts[key]}" for key in sorted(status_counts))
           or "none")
    )
    if status_bytes:
        print(
            "  Sum of size_bytes by status: "
            + ", ".join(f"{key or '(blank)'}={status_bytes[key]:,}" for key in sorted(status_bytes))
        )
    if year_counts:
        print(
            "  Records by year: "
            + ", ".join(f"{year}={year_counts[year]}" for year in sorted(year_counts))
        )
    if timestamps:
        print(f"  Recorded timestamp range: {min(timestamps)} to {max(timestamps)}")
    if invalid_sizes:
        warnings.append(f"{invalid_sizes} download-log rows have invalid size_bytes values.")

    duplicate_successes = [key for key, count in successful_keys.items() if count > 1]
    if duplicate_successes:
        warnings.append(
            f"{len(duplicate_successes)} successful station-year download-log keys are duplicated."
        )
    unlogged = set(station_members) - set(successful_keys)
    if unlogged:
        warnings.append(
            f"{len(unlogged)} station-year archive files have no matching successful "
            "download-log entry."
        )
    if size_mismatches:
        warnings.extend(f"Download size mismatch: {message}." for message in size_mismatches)
    return warnings


def inspect_station_file(archive: ZipFile, member: ZipInfo) -> StationFileStats:
    """Count nonblank data records and capture the header in a streaming pass."""
    path = PurePosixPath(member.filename)
    stats = StationFileStats(
        path=member.filename,
        year=path.parts[0] if len(path.parts) == 2 else "unknown",
        status="zero-byte" if member.file_size == 0 else "no-header",
    )
    if member.file_size == 0:
        return stats

    with archive.open(member) as binary_stream:
        text_stream = io.TextIOWrapper(binary_stream, encoding="utf-8-sig", newline="")
        reader = csv.reader(text_stream)
        first_record = next(reader, None)
        if first_record:
            stats.header = first_record
            stats.status = "header-only"
        elif first_record is None:
            stats.status = "no-header"
        else:
            stats.status = "no-header"
        for row in reader:
            if row:
                stats.observation_rows += 1
        if stats.header is None and first_record:
            stats.observation_rows += 1
        if stats.header is not None and stats.observation_rows:
            stats.status = "with-observations"
    return stats


def inspect_station_files(
    archive: ZipFile, members: list[ZipInfo], show_files: bool
) -> tuple[list[StationFileStats], list[str]]:
    """Inspect all station-year CSVs one at a time and summarize header consistency."""
    station_members = [
        member
        for member in members
        if not member.is_dir() and is_station_year_csv(PurePosixPath(member.filename))
    ]
    stats_list: list[StationFileStats] = []
    warnings: list[str] = []
    reference_header: list[str] | None = None
    reference_path = ""
    mismatches: list[tuple[str, list[str]]] = []

    for member in station_members:
        try:
            stats = inspect_station_file(archive, member)
        except (BadZipFile, OSError, UnicodeError, csv.Error, RuntimeError) as error:
            path = PurePosixPath(member.filename)
            stats = StationFileStats(
                path=member.filename,
                year=path.parts[0] if len(path.parts) == 2 else "unknown",
                status="read-error",
            )
            warnings.append(f"Could not inspect {member.filename}: {error}")
        stats_list.append(stats)
        if stats.header is not None:
            if reference_header is None:
                reference_header = stats.header
                reference_path = stats.path
            elif stats.header != reference_header:
                mismatches.append((stats.path, stats.header))

    print("\nStation-year CSV header consistency:")
    if reference_header is None:
        print("  No readable station-year headers were found.")
    elif mismatches:
        print(
            f"  INCONSISTENT: {len(mismatches)} of {sum(s.header is not None for s in stats_list)} "
            f"readable headers differ from {reference_path}."
        )
        for path, header in mismatches:
            missing = [column for column in reference_header if column not in header]
            additional = [column for column in header if column not in reference_header]
            order_only = not missing and not additional
            detail = "column order differs" if order_only else (
                f"missing={missing}; additional={additional}"
            )
            print(f"  {path}: {detail}")
        warnings.append(f"{len(mismatches)} station-year CSV headers are inconsistent.")
    else:
        readable_count = sum(stats.header is not None for stats in stats_list)
        print(f"  Consistent across all {readable_count} readable station-year CSV headers.")

    years: dict[str, dict[str, int]] = defaultdict(
        lambda: {"files": 0, "with_observations": 0, "observations": 0,
                 "zero_byte": 0, "header_only": 0, "no_header": 0, "read_error": 0}
    )
    for stats in stats_list:
        summary = years[stats.year]
        summary["files"] += 1
        if stats.status == "with-observations":
            summary["with_observations"] += 1
            summary["observations"] += stats.observation_rows
        elif stats.status == "zero-byte":
            summary["zero_byte"] += 1
        elif stats.status == "header-only":
            summary["header_only"] += 1
        elif stats.status == "read-error":
            summary["read_error"] += 1
        else:
            summary["no_header"] += 1

    print("\nStation-year observation summary by year:")
    for year in sorted(years):
        summary = years[year]
        print(
            f"  {year}: {summary['with_observations']}/{summary['files']} files with "
            f"observations; {summary['observations']:,} rows"
            f" (zero-byte={summary['zero_byte']}, header-only={summary['header_only']}, "
            f"no-header={summary['no_header']}, read-error={summary['read_error']})"
        )

    totals = Counter(stats.status for stats in stats_list)
    total_rows = sum(stats.observation_rows for stats in stats_list)
    print(
        f"  Overall: {len(stats_list)} station-year files; "
        f"{totals['with-observations']} with observations, "
        f"{totals['header-only']} header-only, {totals['zero-byte']} zero-byte, "
        f"{totals['no-header']} without a header, {totals['read-error']} read errors; "
        f"{total_rows:,} observation rows."
    )
    if show_files:
        print("\nPer-file observation row counts:")
        for stats in stats_list:
            print(f"  {stats.path}: {stats.observation_rows:,} rows ({stats.status})")
    else:
        print("  Use --show-files to print each station-year CSV row count.")

    return stats_list, warnings


def run_inspection(archive_path: Path, show_files: bool) -> int:
    """Inspect archive metadata and station-year CSVs; return a CLI status."""
    if not archive_path.is_file():
        print(f"Error: archive does not exist or is not a file: {archive_path}", file=sys.stderr)
        return 1
    try:
        archive = ZipFile(archive_path)
    except (BadZipFile, OSError) as error:
        print(f"Error: cannot open ZIP archive {archive_path}: {error}", file=sys.stderr)
        return 1

    warnings: list[str] = []
    with archive:
        members = archive.infolist()
        files = [member for member in members if not member.is_dir()]
        csv_files = [
            member for member in files
            if PurePosixPath(member.filename).suffix.lower() == ".csv"
        ]
        station_members = {
            (
                PurePosixPath(member.filename).parts[0],
                PurePosixPath(member.filename).stem.removesuffix("_1Hr"),
            ): member
            for member in files
            if is_station_year_csv(PurePosixPath(member.filename))
        }
        station_csvs = [
            member for member in csv_files
            if is_station_year_csv(PurePosixPath(member.filename))
        ]
        metadata_csvs = [
            member for member in csv_files
            if PurePosixPath(member.filename).name.lower() in METADATA_CSV_NAMES
        ]
        other_csvs = [
            member for member in csv_files
            if member not in station_csvs and member not in metadata_csvs
        ]

        print(f"Archive: {archive_path}")
        print(f"Total files: {len(files)}; CSV files: {len(csv_files)}")
        print(f"Station-year measurement CSV files: {len(station_csvs)}")
        print(
            "Documented filename form: "
            "YEAR/site_<site_id>_<station>_<agency>_1Hr.csv"
        )
        print("\nMetadata CSV files:")
        if metadata_csvs:
            for member in metadata_csvs:
                print(f"  {member.filename}")
        else:
            print("  None found.")
        print("Other CSV files not matching the station-year pattern:")
        if other_csvs:
            for member in other_csvs:
                print(f"  {member.filename}")
            warnings.append(f"{len(other_csvs)} CSV files are not recognized as metadata.")
        else:
            print("  None")

        data_dictionary_member = member_by_name(members, "DATA_DICTIONARY.md")
        readme_member = member_by_name(members, "README.md")
        if data_dictionary_member is None:
            warnings.append("DATA_DICTIONARY.md is missing.")
        else:
            try:
                summarize_data_dictionary(read_small_text(archive, data_dictionary_member))
            except (BadZipFile, OSError, UnicodeError, RuntimeError) as error:
                warnings.append(f"Could not read DATA_DICTIONARY.md: {error}")

        readme_total = None
        if readme_member is None:
            warnings.append("README.md is missing.")
        else:
            try:
                readme_total = summarize_readme(read_small_text(archive, readme_member))
            except (BadZipFile, OSError, UnicodeError, RuntimeError) as error:
                warnings.append(f"Could not read README.md: {error}")

        stats_list, station_warnings = inspect_station_files(
            archive, list(station_members.values()), show_files
        )
        warnings.extend(station_warnings)

        actual_by_year = Counter(stats.year for stats in stats_list)
        coverage_member = member_by_name(members, "STATION_COVERAGE.csv")
        _, coverage_warnings = inspect_coverage(archive, coverage_member, actual_by_year)
        warnings.extend(coverage_warnings)

        log_member = member_by_name(members, "_download_log.csv")
        warnings.extend(summarize_download_log(archive, log_member, station_members))

        if readme_total is not None and readme_total != len(station_csvs):
            warnings.append(
                f"README.md states {readme_total} station-year files; "
                f"the archive filename pattern matches {len(station_csvs)}."
            )

    print("\nWarnings and inconsistencies:")
    if warnings:
        for warning in warnings:
            print(f"  WARNING: {warning}")
    else:
        print("  None")
    return 0


def main() -> int:
    """Run the metadata inspection command."""
    args = parse_args()
    return run_inspection(args.archive, args.show_files)


if __name__ == "__main__":
    raise SystemExit(main())
