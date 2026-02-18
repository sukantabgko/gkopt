import argparse
import calendar
import time
import zipfile
from datetime import datetime
from pathlib import Path

import polars as pl


DEFAULT_FILES = (
    "forecastdata_full_export.csv",
    "gg_gkfs_prod.actualdata.csv",
    "scheduledata_full_export.csv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter forecast, actual, and schedule CSVs to the last N months."
    )
    parser.add_argument(
        "--months",
        type=int,
        default=None,
        help="Number of months to keep from the latest date in each file.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing the input CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("filtered_data"),
        help="Directory to write filtered CSV files.",
    )
    parser.add_argument(
        "--sscode",
        type=str,
        default=None,
        help="If provided, filter to this sscode for all input files that include the column.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def subtract_months(value: datetime, months: int) -> datetime:
    if months < 0:
        raise ValueError("months must be non-negative")
    year = value.year
    month = value.month - months
    while month <= 0:
        month += 12
        year -= 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def _ensure_datetime(lf: pl.LazyFrame, date_col: str) -> pl.LazyFrame:
    if hasattr(lf, "collect_schema"):
        schema = lf.collect_schema()
    else:
        schema = lf.schema
    if schema.get(date_col) == pl.Utf8:
        return lf.with_columns(
            pl.col(date_col)
            .str.strptime(pl.Datetime, strict=False, exact=False)
            .alias(date_col)
        )
    return lf


def _collect_lazy(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(engine="streaming")
    except TypeError:
        return lf.collect(streaming=True)


def max_date_for_file(path: Path, date_col: str) -> datetime:
    lf = pl.scan_csv(
        path,
        try_parse_dates=True,
        infer_schema_length=1000,
    )
    lf = lf.select(date_col)
    lf = _ensure_datetime(lf, date_col)
    max_date = _collect_lazy(lf.select(pl.col(date_col).max())).item()
    if max_date is None:
        raise ValueError(f"No valid dates found in {path}")
    return max_date


def filter_last_months(
    input_path: Path,
    output_path: Path,
    months: int,
    date_col: str = "date",
) -> None:
    max_date = max_date_for_file(input_path, date_col)
    cutoff = subtract_months(max_date, months)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lf = pl.scan_csv(
        input_path,
        try_parse_dates=True,
        infer_schema_length=1000,
    )
    lf = _ensure_datetime(lf, date_col)
    filtered = lf.filter(pl.col(date_col) >= pl.lit(cutoff))

    start_time = time.perf_counter()
    if hasattr(pl.LazyFrame, "sink_csv"):
        filtered.sink_csv(output_path)
    else:
        _collect_lazy(filtered).write_csv(output_path)
    elapsed = time.perf_counter() - start_time

    print(
        f"{input_path.name}: max_date={max_date} cutoff={cutoff} "
        f"elapsed={elapsed:.2f}s output={output_path}"
    )


def _has_column(lf: pl.LazyFrame, col: str) -> bool:
    if hasattr(lf, "collect_schema"):
        schema = lf.collect_schema()
    else:
        schema = lf.schema
    return col in schema


def export_filtered_parquet_zip(
    input_path: Path,
    output_path: Path,
    date_col: str,
    months: int | None,
    sscode: str | None,
    force: bool,
) -> None:
    if not str(output_path).endswith(".parquet.zip"):
        raise ValueError("Output path must end with .parquet.zip")
    if output_path.exists() and not force:
        print(f"filtered export exists, skipping: {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lf = pl.scan_csv(
        input_path,
        try_parse_dates=True,
        infer_schema_length=1000,
    )

    filters_applied = []
    if months is not None:
        max_date = max_date_for_file(input_path, date_col)
        cutoff = subtract_months(max_date, months)
        lf = _ensure_datetime(lf, date_col)
        lf = lf.filter(pl.col(date_col) >= pl.lit(cutoff))
        filters_applied.append(f"months={months} cutoff={cutoff}")

    if sscode is not None:
        if _has_column(lf, "sscode"):
            lf = lf.filter(pl.col("sscode") == sscode)
            filters_applied.append(f"sscode={sscode}")
        else:
            print(f"{input_path.name}: no sscode column, skipping sscode filter")

    start_time = time.perf_counter()
    parquet_path = output_path.with_suffix("")
    _collect_lazy(lf).write_parquet(parquet_path)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(parquet_path, arcname=parquet_path.name)
    try:
        parquet_path.unlink()
    except OSError:
        pass
    elapsed = time.perf_counter() - start_time

    filters = " ".join(filters_applied) if filters_applied else "none"
    print(f"{input_path.name}: filters={filters} elapsed={elapsed:.2f}s output={output_path}")


def main() -> None:
    args = parse_args()
    if args.months is not None and args.months <= 0:
        raise ValueError("--months must be a positive integer")

    if args.months is None and not args.sscode:
        raise ValueError("Provide --months for filtering, or --sscode for sscode export.")

    name_map = {
        "forecastdata_full_export.csv": "forecastdata",
        "gg_gkfs_prod.actualdata.csv": "actualdata",
        "scheduledata_full_export.csv": "scheduledata",
    }
    for filename in DEFAULT_FILES:
        input_path = args.input_dir / filename
        if not input_path.exists():
            raise FileNotFoundError(f"Missing input file: {input_path}")
        stem = name_map.get(filename, Path(filename).stem)
        suffix = f"_{args.sscode}" if args.sscode else ""
        output_path = args.output_dir / f"{stem}{suffix}.parquet.zip"

        export_filtered_parquet_zip(
            input_path=input_path,
            output_path=output_path,
            date_col="date",
            months=args.months,
            sscode=args.sscode,
            force=args.force,
        )


if __name__ == "__main__":
    main()
