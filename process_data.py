from __future__ import annotations

import argparse
import calendar
import json
import time
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path

import polars as pl

DEFAULT_FILES = {
    "forecast": "forecastdata.parquet.zip",
    "actual": "actualdata.parquet.zip",
    "schedule": "scheduledata.parquet.zip",
}

SOURCE_CSV_FILES = (
    "forecastdata_full_export.csv",
    "gg_gkfs_prod.actualdata.csv",
    "scheduledata_full_export.csv",
)

NAME_MAP = {
    "forecastdata_full_export.csv": "forecastdata",
    "gg_gkfs_prod.actualdata.csv": "actualdata",
    "scheduledata_full_export.csv": "scheduledata",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process forecast/actual/schedule data.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--filter",
        action="store_true",
        help="Run filtering mode (from source CSVs).",
    )
    mode_group.add_argument(
        "--process",
        action="store_true",
        help="Run processing mode (default).",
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
        default=None,
        help="Input directory (CSV for filter mode, parquet.zip for process mode).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults depend on mode and sscode.",
    )
    parser.add_argument(
        "--sscode",
        type=str,
        default=None,
        help="Filter to this sscode for datasets that include the column.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DEFAULT_FILES.keys()),
        default=sorted(DEFAULT_FILES.keys()),
        help="Datasets to process.",
    )
    parser.add_argument(
        "--flatten",
        action="store_true",
        help="Flatten blocks into one row per block.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean flattened data and save *_flat_clean outputs.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge cleaned forecast/schedule data (and optional future merges).",
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="Limit number of input rows per dataset (useful for sampling).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def load_parquet_zip(path: Path) -> pl.DataFrame:
    with zipfile.ZipFile(path, "r") as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".parquet")]
        if not names:
            raise FileNotFoundError(f"No parquet found in {path}")
        data = zf.read(names[0])
    return pl.read_parquet(BytesIO(data))


def load_parquet_or_csv(base_path: Path, csv_path: Path) -> pl.DataFrame:
    if base_path.exists():
        return load_parquet_zip(base_path)
    if csv_path.exists():
        return pl.read_csv(csv_path)
    raise FileNotFoundError(f"Missing data file: {base_path} or {csv_path}")


def load_data(input_dir: Path, datasets: list[str], limit_rows: int | None) -> dict[str, pl.DataFrame]:
    data: dict[str, pl.DataFrame] = {}
    for name in datasets:
        path = input_dir / DEFAULT_FILES[name]
        if not path.exists():
            raise FileNotFoundError(path)
        df = load_parquet_zip(path)
        if limit_rows is not None:
            df = df.head(limit_rows)
        data[name] = df
    return data


def flatten_forecast_or_schedule(df: pl.DataFrame) -> pl.DataFrame:
    if "blocks" not in df.columns:
        raise ValueError("Missing 'blocks' column")

    meta_cols = [c for c in df.columns if c != "blocks"]
    blocks_raw = df.get_column("blocks").to_list()
    blocks_parsed = [json.loads(x) if x else [] for x in blocks_raw]
    df2 = df.select(meta_cols).with_columns(pl.Series("blocks_list", blocks_parsed))

    df2 = df2.explode("blocks_list").unnest("blocks_list")
    df2 = df2.with_columns(
        pl.col("time").str.strptime(pl.Datetime, strict=False, exact=False).alias("time")
    )
    df2 = df2.with_columns(pl.col("time").dt.date().alias("day"))
    return df2


def _block_index(col_name: str) -> int:
    left = col_name.find("[")
    right = col_name.find("]")
    return int(col_name[left + 1 : right])


def _block_columns(df: pl.DataFrame, attr: str) -> list[str]:
    cols = [c for c in df.columns if c.startswith("blocks[") and c.endswith(f"].{attr}")]
    return sorted(cols, key=_block_index)


def flatten_actual(df: pl.DataFrame) -> pl.DataFrame:
    attrs = [
        "block",
        "time",
        "avc",
        "power",
        "windspeed",
        "ghirr",
        "flowrate",
        "revno",
        "facode",
    ]
    attr_cols = {attr: _block_columns(df, attr) for attr in attrs}
    present_attrs = {k: v for k, v in attr_cols.items() if v}

    meta_cols = [c for c in df.columns if not c.startswith("blocks[")]
    list_exprs = [pl.concat_list([pl.col(c) for c in cols]).alias(attr) for attr, cols in present_attrs.items()]

    df2 = df.select([*meta_cols, *list_exprs])
    df2 = df2.explode(list(present_attrs.keys()))

    if "time" in df2.columns:
        if df2.schema.get("time") == pl.Utf8:
            df2 = df2.with_columns(
                pl.col("time").str.strptime(pl.Datetime, strict=False, exact=False).alias("time")
            )
        df2 = df2.with_columns(pl.col("time").dt.date().alias("day"))
    return df2


def flatten_blocks(data: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    out: dict[str, pl.DataFrame] = {}
    for name, df in data.items():
        if name in ("forecast", "schedule"):
            out[name] = flatten_forecast_or_schedule(df)
        elif name == "actual":
            out[name] = flatten_actual(df)
        else:
            out[name] = df
    return out


def save_parquet_zip(df: pl.DataFrame, output_path: Path, force: bool) -> None:
    if output_path.exists() and not force:
        print(f"skip existing: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = output_path.with_suffix("")
    df.write_parquet(parquet_path)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(parquet_path, arcname=parquet_path.name)
    try:
        parquet_path.unlink()
    except OSError:
        pass


def save_csv(df: pl.DataFrame, output_path: Path, force: bool) -> None:
    if output_path.exists() and not force:
        print(f"skip existing: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.write_csv(output_path)
    except OSError as exc:
        if "being used by another process" not in str(exc):
            raise
        suffix = time.strftime("%Y%m%d_%H%M%S")
        alt_path = output_path.with_suffix(f".{suffix}.csv")
        df.write_csv(alt_path)
        print(f"csv locked, wrote alternate file: {alt_path}")


def save_data(output_dir: Path, data: dict[str, pl.DataFrame], force: bool) -> None:
    name_map = {
        "forecast": "forecastdata_flat.parquet.zip",
        "actual": "actualdata_flat.parquet.zip",
        "schedule": "scheduledata_flat.parquet.zip",
    }
    pqt_dir = output_dir / "pqtzip"
    csv_dir = output_dir / "csv"
    for name, df in data.items():
        filename = name_map.get(name, f"{name}_blocks_flat.parquet.zip")
        save_parquet_zip(df, pqt_dir / filename, force=force)
        csv_name = filename.replace(".parquet.zip", ".csv")
        save_csv(df, csv_dir / csv_name, force=force)


def transform_data_placeholders(data: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    # Placeholder for future transformation steps
    return data


def load_flattened_data(output_dir: Path, datasets: list[str]) -> dict[str, pl.DataFrame]:
    data: dict[str, pl.DataFrame] = {}
    name_map = {
        "forecast": "forecastdata_flat.parquet.zip",
        "actual": "actualdata_flat.parquet.zip",
        "schedule": "scheduledata_flat.parquet.zip",
    }
    pqt_dir = output_dir / "pqtzip"
    for name in datasets:
        filename = name_map.get(name, f"{name}_blocks_flat.parquet.zip")
        path = pqt_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing flattened file: {path}")
        data[name] = load_parquet_zip(path)
    return data


def clean_flattened_data(data: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    drop_cols = [
        "magickey",
        "enabled",
        "plants",
        "createdby",
        "createdon",
        "updatedby",
        "updatedon",
        "_class",
        "ghirr",
        "flowrate",
    ]
    out: dict[str, pl.DataFrame] = {}
    for name, df in data.items():
        cols = [c for c in drop_cols if c in df.columns]
        cleaned = df.drop(cols)
        cleaned = cleaned.with_row_index("index")

        # Rename date/time columns for exec/forecast logic.
        rename_map = {}
        if "date" in cleaned.columns:
            rename_map["date"] = "execdtm"
        if "time" in cleaned.columns:
            rename_map["time"] = "forecastdtm"
        if rename_map:
            cleaned = cleaned.rename(rename_map)

        # Exec-related columns from execdtm.
        if "execdtm" in cleaned.columns:
            cleaned = cleaned.with_columns(
                pl.col("execdtm").dt.strftime("%Y-%m-%d").alias("execdate"),
                (
                    (
                        pl.col("execdtm").dt.hour().cast(pl.Int32) * 60
                        + pl.col("execdtm").dt.minute().cast(pl.Int32)
                    )
                    // 15
                    + 1
                ).alias("execslot"),
            )
            cleaned = cleaned.with_columns(
                (
                    pl.col("execdate").str.replace_all("-", "_")
                    + "_"
                    + pl.col("execslot").cast(pl.Utf8)
                ).alias("execdt_slot")
            )
        else:
            print(f"{name}: missing execdtm column; skipping exec columns")

        # Forecast-related columns from forecastdtm.
        if "forecastdtm" in cleaned.columns:
            cleaned = cleaned.with_columns(
                pl.col("forecastdtm").dt.strftime("%Y-%m-%d").alias("forecastdate"),
                (
                    (
                        pl.col("forecastdtm").dt.hour().cast(pl.Int32) * 60
                        + pl.col("forecastdtm").dt.minute().cast(pl.Int32)
                    )
                    // 15
                    + 1
                ).alias("forecastslot"),
            )
            cleaned = cleaned.with_columns(
                (
                    pl.col("forecastdate").str.replace_all("-", "_")
                    + "_"
                    + pl.col("forecastslot").cast(pl.Utf8)
                ).alias("forecastdt_slot")
            )
        else:
            print(f"{name}: missing forecastdtm column; skipping forecast columns")

        # Replace NaN in float columns with -1 (only if NaN exists).
        float_cols = [c for c, t in cleaned.schema.items() if t == pl.Float64]
        nan_cols = []
        if float_cols:
            nan_counts = cleaned.select([pl.col(c).is_nan().sum().alias(c) for c in float_cols])
            nan_cols = [c for c in float_cols if nan_counts[c][0] > 0]
            if nan_cols:
                cleaned = cleaned.with_columns(
                    [
                        pl.when(pl.col(c).is_nan()).then(-1).otherwise(pl.col(c)).alias(c)
                        for c in nan_cols
                    ]
                )

        # Convert select numeric columns to Decimal for actual dataset.
        if name == "actual":
            casts = []
            if "avc" in cleaned.columns:
                casts.append(pl.col("avc").cast(pl.Decimal(18, 2)).alias("avc"))
            if "windspeed" in cleaned.columns:
                casts.append(pl.col("windspeed").cast(pl.Decimal(18, 2)).alias("windspeed"))
            if "power" in cleaned.columns:
                casts.append(pl.col("power").cast(pl.Decimal(18, 4)).alias("power"))
            if casts:
                cleaned = cleaned.with_columns(casts)

        # Column ordering with anchors.
        ordered = ["index"]
        if "_id" in cleaned.columns:
            ordered.append("_id")
        if "execdtm" in cleaned.columns:
            ordered.append("execdtm")
            for col in ("execdate", "execslot", "execdt_slot"):
                if col in cleaned.columns:
                    ordered.append(col)
        if "sscode" in cleaned.columns and "sscode" not in ordered:
            ordered.append("sscode")
        if "forecastdtm" in cleaned.columns:
            # Ensure forecastdtm is placed once.
            if "forecastdtm" not in ordered:
                ordered.append("forecastdtm")
            for col in ("forecastdate", "forecastslot", "forecastdt_slot"):
                if col in cleaned.columns:
                    ordered.append(col)
        ordered.extend([c for c in cleaned.columns if c not in ordered])
        out[name] = cleaned.select(ordered)
    return out


def save_clean_data(output_dir: Path, data: dict[str, pl.DataFrame], force: bool) -> None:
    name_map = {
        "forecast": "forecastdata_flat_clean.parquet.zip",
        "actual": "actualdata_flat_clean.parquet.zip",
        "schedule": "scheduledata_flat_clean.parquet.zip",
    }
    pqt_dir = output_dir / "pqtzip"
    csv_dir = output_dir / "csv"
    for name, df in data.items():
        filename = name_map.get(name, f"{name}_blocks_flat_clean.parquet.zip")
        save_parquet_zip(df, pqt_dir / filename, force=force)
        csv_name = filename.replace(".parquet.zip", ".csv")
        save_csv(df, csv_dir / csv_name, force=force)


def load_clean_data(output_dir: Path, datasets: list[str]) -> dict[str, pl.DataFrame]:
    data: dict[str, pl.DataFrame] = {}
    name_map = {
        "forecast": "forecastdata_flat_clean.parquet.zip",
        "actual": "actualdata_flat_clean.parquet.zip",
        "schedule": "scheduledata_flat_clean.parquet.zip",
    }
    pqt_dir = output_dir / "pqtzip"
    csv_dir = output_dir / "csv"
    for name in datasets:
        filename = name_map.get(name, f"{name}_blocks_flat_clean.parquet.zip")
        parquet_path = pqt_dir / filename
        csv_path = csv_dir / filename.replace(".parquet.zip", ".csv")
        data[name] = load_parquet_or_csv(parquet_path, csv_path)
    return data


def merge_forecast_schedule(output_dir: Path, force: bool) -> None:
    start_time = time.perf_counter()
    print("merge: forecast+schedule start")
    data = load_clean_data(output_dir, ["forecast", "schedule"])
    forecast = data["forecast"]
    schedule = data["schedule"]

    key_cols = ["sscode", "forecastdt_slot", "facode"]
    for col in key_cols:
        if col not in forecast.columns or col not in schedule.columns:
            raise ValueError(f"Missing key column {col} in forecast/schedule")

    # Prepare forecast with scheduled flag and forecast values.
    forecast = forecast.with_columns(pl.lit(0).alias("scheduled"))
    if "avc" in forecast.columns:
        forecast = forecast.rename({"avc": "avc_fcst"})
    if "power" in forecast.columns:
        forecast = forecast.rename({"power": "power_fcst"})
    if "windspeed" in forecast.columns:
        forecast = forecast.rename({"windspeed": "windspeed_fcst"})

    # Prepare schedule values with suffix and match marker.
    schedule_sel = schedule.select(
        key_cols
        + [
            c
            for c in ["avc", "power", "windspeed"]
            if c in schedule.columns
        ]
    )
    if "avc" in schedule_sel.columns:
        schedule_sel = schedule_sel.rename({"avc": "avc_sched"})
    if "power" in schedule_sel.columns:
        schedule_sel = schedule_sel.rename({"power": "power_sched"})
    if "windspeed" in schedule_sel.columns:
        schedule_sel = schedule_sel.rename({"windspeed": "windspeed_sched"})
    schedule_sel = schedule_sel.with_columns(pl.lit(1).alias("scheduled"))

    merged = forecast.join(schedule_sel, on=key_cols, how="left", suffix="_sched")
    if "scheduled_sched" in merged.columns:
        merged = merged.with_columns(
            pl.when(pl.col("scheduled_sched").is_not_null())
            .then(1)
            .otherwise(pl.col("scheduled"))
            .alias("scheduled")
        ).drop(["scheduled_sched"])

    # Save merged output.
    merged_filename = "forecast_schedule_merged_flat_clean.parquet.zip"
    pqt_dir = output_dir / "pqtzip"
    save_parquet_zip(merged, pqt_dir / merged_filename, force=force)
    save_csv(merged, output_dir / "csv" / merged_filename.replace(".parquet.zip", ".csv"), force=force)

    # Data gap: schedule rows not in forecast by key.
    forecast_keys = forecast.select(key_cols).unique()
    schedule_keys = schedule.select(key_cols).unique()
    gap_keys = schedule_keys.join(forecast_keys, on=key_cols, how="anti")
    if gap_keys.height > 0:
        datagap = gap_keys.join(schedule, on=key_cols, how="left")
        gap_filename = "forecast_schedule_datagap.parquet.zip"
        save_parquet_zip(datagap, pqt_dir / gap_filename, force=force)
        save_csv(datagap, output_dir / "csv" / gap_filename.replace(".parquet.zip", ".csv"), force=force)
    print(f"merge: forecast+schedule done in {time.perf_counter() - start_time:.2f}s")


def merge_forecast_schedule_actual(output_dir: Path, force: bool) -> None:
    start_time = time.perf_counter()
    print("merge: forecast+schedule+actual start")

    fs_filename = "forecast_schedule_merged_flat_clean.parquet.zip"
    pqt_dir = output_dir / "pqtzip"
    fs_parquet = pqt_dir / fs_filename
    fs_csv = output_dir / "csv" / fs_filename.replace(".parquet.zip", ".csv")
    fsmerged = load_parquet_or_csv(fs_parquet, fs_csv)

    actual_filename = "actualdata_flat_clean.parquet.zip"
    actual_parquet = pqt_dir / actual_filename
    actual_csv = output_dir / "csv" / actual_filename.replace(".parquet.zip", ".csv")
    actual = load_parquet_or_csv(actual_parquet, actual_csv)

    key_cols = ["sscode", "forecastdt_slot"]
    for col in key_cols:
        if col not in fsmerged.columns:
            raise ValueError(f"Missing key column {col} in forecast+schedule merged data")
        if col not in actual.columns:
            raise ValueError(f"Missing key column {col} in actual data")

    fsmerged = fsmerged.with_columns(pl.lit(0).alias("actual"))
    fs_scheduled = fsmerged.filter(pl.col("scheduled") == 1)

    actual_sel = actual.select(
        key_cols
        + [
            c
            for c in ["avc", "power", "windspeed"]
            if c in actual.columns
        ]
    )
    if "avc" in actual_sel.columns:
        actual_sel = actual_sel.rename({"avc": "avc_act"})
    if "power" in actual_sel.columns:
        actual_sel = actual_sel.rename({"power": "power_act"})
    if "windspeed" in actual_sel.columns:
        actual_sel = actual_sel.rename({"windspeed": "windspeed_act"})
    actual_sel = actual_sel.with_columns(pl.lit(1).alias("actual"))

    merged_sched = fs_scheduled.join(actual_sel, on=key_cols, how="left", suffix="_act")
    if "actual_act" in merged_sched.columns:
        merged_sched = merged_sched.with_columns(
            pl.when(pl.col("actual_act").is_not_null())
            .then(1)
            .otherwise(pl.col("actual"))
            .alias("actual")
        ).drop(["actual_act"])

    fs_non_sched = fsmerged.filter(pl.col("scheduled") != 1)
    # Ensure fs_non_sched has the same columns/dtypes as merged_sched before concat.
    for col, dtype in merged_sched.schema.items():
        if col not in fs_non_sched.columns:
            fs_non_sched = fs_non_sched.with_columns(pl.lit(None).cast(dtype).alias(col))
    fs_non_sched = fs_non_sched.select(merged_sched.columns)
    merged_all = pl.concat([merged_sched, fs_non_sched], how="vertical")

    merged_filename = "forecast_schedule_actual_merged_flat_clean.parquet.zip"
    save_parquet_zip(merged_all, pqt_dir / merged_filename, force=force)
    save_csv(merged_all, output_dir / "csv" / merged_filename.replace(".parquet.zip", ".csv"), force=force)

    # Data gap: actual rows not in scheduled keys by key.
    fs_keys = fs_scheduled.select(key_cols).unique()
    actual_keys = actual.select(key_cols).unique()
    gap_keys = actual_keys.join(fs_keys, on=key_cols, how="anti")
    if gap_keys.height > 0:
        datagap = gap_keys.join(actual, on=key_cols, how="left")
        gap_filename = "schedule_actual_datagap.parquet.zip"
        sort_cols = [c for c in ["forecastdate", "forecastslot"] if c in datagap.columns]
        if sort_cols:
            datagap = datagap.sort(sort_cols)
        if "index" in datagap.columns:
            datagap = datagap.drop("index")
        datagap = datagap.with_row_index("index")
        save_csv(datagap, output_dir / "csv" / gap_filename.replace(".parquet.zip", ".csv"), force=force)

    # Data gap: scheduled keys not in actual.
    missing_actual_keys = fs_keys.join(actual_keys, on=key_cols, how="anti")
    if missing_actual_keys.height > 0:
        missing_actual = missing_actual_keys.join(fs_scheduled, on=key_cols, how="left")
        missing_filename = "actual_schedule_datagap.parquet.zip"
        sort_cols = [c for c in ["forecastdate", "forecastslot"] if c in missing_actual.columns]
        if sort_cols:
            missing_actual = missing_actual.sort(sort_cols)
        if "index" in missing_actual.columns:
            missing_actual = missing_actual.drop("index")
        missing_actual = missing_actual.with_row_index("index")
        save_csv(missing_actual, output_dir / "csv" / missing_filename.replace(".parquet.zip", ".csv"), force=force)

    print(f"merge: forecast+schedule+actual done in {time.perf_counter() - start_time:.2f}s")


def save_final_output(output_dir: Path, force: bool) -> None:
    pqt_dir = output_dir / "pqtzip"
    merged_filename = "forecast_schedule_actual_merged_flat_clean.parquet.zip"
    merged_parquet = pqt_dir / merged_filename
    merged_csv = output_dir / "csv" / merged_filename.replace(".parquet.zip", ".csv")
    merged = load_parquet_or_csv(merged_parquet, merged_csv)

    drop_cols = [
        "_id",
        "execdtm",
        "execdate",
        "execslot",
        "sscode",
        "forecastdtm",
        "block",
        "revno",
        "day",
    ]
    cols = [c for c in drop_cols if c in merged.columns]
    final_df = merged.drop(cols)
    if "index" in final_df.columns:
        final_df = final_df.drop("index")
    final_df = final_df.with_row_index("index")

    final_dir = output_dir.parent / "final"
    final_name = "forecast_schedule_actual_merged_final.parquet.zip"
    save_parquet_zip(final_df, final_dir / final_name, force=force)
    save_csv(final_df, final_dir / final_name.replace(".parquet.zip", ".csv"), force=force)


def run_merge_pipeline(output_dir: Path, force: bool) -> None:
    start_time = time.perf_counter()
    print("merge: start")
    step_start = time.perf_counter()
    merge_forecast_schedule(output_dir, force=force)
    step_start = time.perf_counter()
    merge_forecast_schedule_actual(output_dir, force=force)
    step_start = time.perf_counter()
    save_final_output(output_dir, force=force)
    print(f"merge: final output done in {time.perf_counter() - step_start:.2f}s")
    print(f"merge: total done in {time.perf_counter() - start_time:.2f}s")


def process(
    input_dir: Path,
    output_dir: Path,
    datasets: list[str],
    limit_rows: int | None,
    do_flatten: bool,
    do_clean: bool,
    do_merge: bool,
    force: bool,
) -> None:
    total_start = time.perf_counter()
    print("process: start")

    # Step 1: Load
    step_start = time.perf_counter()
    data = load_data(input_dir, datasets, limit_rows)
    print(f"process: load done in {time.perf_counter() - step_start:.2f}s")

    # Placeholder for additional transformations
    data = transform_data_placeholders(data)

    # Step 2: Flatten (optional)
    if do_flatten:
        step_start = time.perf_counter()
        data = flatten_blocks(data)
        save_data(output_dir, data, force=force)
        print(f"process: flatten+save done in {time.perf_counter() - step_start:.2f}s")

    # Step 3: Clean flattened data (optional)
    if do_clean:
        step_start = time.perf_counter()
        flat = load_flattened_data(output_dir, datasets)
        if "actual" in datasets:
            actual_parquet = output_dir / "pqtzip" / "actualdata_flat.parquet.zip"
            actual_csv = output_dir / "csv" / "actualdata_flat.csv"
            flat["actual"] = load_parquet_or_csv(actual_parquet, actual_csv)
        cleaned = clean_flattened_data(flat)
        save_clean_data(output_dir, cleaned, force=force)
        print(f"process: clean+save done in {time.perf_counter() - step_start:.2f}s")

    if do_merge:
        step_start = time.perf_counter()
        run_merge_pipeline(output_dir, force=force)
        print(f"process: merge done in {time.perf_counter() - step_start:.2f}s")
    print(f"process: total done in {time.perf_counter() - total_start:.2f}s")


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


def run_filter_mode(
    input_dir: Path,
    output_dir: Path,
    months: int | None,
    sscode: str | None,
    force: bool,
) -> None:
    if months is not None and months <= 0:
        raise ValueError("--months must be a positive integer")
    if months is None and not sscode:
        raise ValueError("Provide --months for filtering, or --sscode for sscode export.")

    start_time = time.perf_counter()
    print("filter: start")
    for filename in SOURCE_CSV_FILES:
        input_path = input_dir / filename
        if not input_path.exists():
            raise FileNotFoundError(f"Missing input file: {input_path}")
        stem = NAME_MAP.get(filename, Path(filename).stem)
        output_path = output_dir / f"{stem}.parquet.zip"
        export_filtered_parquet_zip(
            input_path=input_path,
            output_path=output_path,
            date_col="date",
            months=months,
            sscode=sscode,
            force=force,
        )
    print(f"filter: done in {time.perf_counter() - start_time:.2f}s")


def main() -> None:
    args = parse_args()
    if args.filter and args.process:
        raise ValueError("Choose only one mode: --filter or --process.")

    if not args.sscode:
        raise ValueError("--sscode is required for default paths.")

    mode = "filter" if args.filter else "process"

    if mode == "filter":
        input_dir = args.input_dir or Path("data")
        output_dir = args.output_dir or (Path("filtered_data") / args.sscode / "raw")
        run_filter_mode(
            input_dir=input_dir,
            output_dir=output_dir,
            months=args.months,
            sscode=args.sscode,
            force=args.force,
        )
        return

    input_dir = args.input_dir or (Path("filtered_data") / args.sscode / "raw")
    output_dir = args.output_dir or (Path("filtered_data") / args.sscode / "process")

    do_flatten = args.flatten or (not args.flatten and not args.clean and not args.merge)
    do_clean = args.clean or (not args.flatten and not args.clean and not args.merge)
    do_merge = args.merge or (not args.flatten and not args.clean and not args.merge)
    process(
        input_dir=input_dir,
        output_dir=output_dir,
        datasets=args.datasets,
        limit_rows=args.limit_rows,
        do_flatten=do_flatten,
        do_clean=do_clean,
        do_merge=do_merge,
        force=args.force,
    )


if __name__ == "__main__":
    main()
