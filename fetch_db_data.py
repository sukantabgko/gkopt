"""
Fetch data from MongoDB collections into Polars DataFrames.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import polars as pl
from pymongo import MongoClient

DEFAULT_COLLECTIONS = {
    "forecast": "forecastdata",
    "schedule": "scheduledata",
    "actual": "actualdata",
}


@dataclass
class FetchConfig:
    db_uri: str
    database: str | None
    collections: dict[str, str]
    date_field: str
    start_dt: datetime
    end_dt: datetime
    filter_in_db: bool
    date_format: str | None
    output_dir: Path
    output_format: str
    limit: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch forecast/schedule/actual data from MongoDB and save via Polars."
    )
    parser.add_argument(
        "--start-date",
        required=True,
        help="Start date in DD-MM-YYYY format.",
    )
    parser.add_argument(
        "--date-field",
        default="date",
        help="Date field name in the documents (default: date).",
    )
    parser.add_argument(
        "--date-format",
        default=None,
        help="Format for parsing string date fields (e.g. %d-%m-%Y %H:%M:%S).",
    )
    parser.add_argument(
        "--db-uri",
        default=None,
        help="MongoDB URI. Defaults to DB_URI env var or .env.",
    )
    parser.add_argument(
        "--database",
        default=None,
        help="Database name override. If omitted, uses database from URI.",
    )
    parser.add_argument(
        "--collections",
        nargs=3,
        metavar=("FORECAST", "SCHEDULE", "ACTUAL"),
        default=[
            DEFAULT_COLLECTIONS["forecast"],
            DEFAULT_COLLECTIONS["schedule"],
            DEFAULT_COLLECTIONS["actual"],
        ],
        help="Collection names for forecast, schedule, actual (in this order).",
    )
    parser.add_argument(
        "--filter-in-db",
        action="store_true",
        help="Apply date range filter in MongoDB (default).",
    )
    parser.add_argument(
        "--no-filter-in-db",
        dest="filter_in_db",
        action="store_false",
        help="Fetch all docs and filter in Polars instead.",
    )
    parser.set_defaults(filter_in_db=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/db_exports"),
        help="Output directory for exported files.",
    )
    parser.add_argument(
        "--format",
        choices=["parquet", "csv"],
        default="parquet",
        help="Output format for exports.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of documents per collection.",
    )
    return parser.parse_args()


def load_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"")
    return values


def resolve_db_uri(cli_uri: str | None) -> str:
    if cli_uri:
        return cli_uri
    env_uri = os.getenv("DB_URI")
    if env_uri:
        return env_uri
    env_path = Path(__file__).resolve().parent / ".env"
    env_values = load_env_file(env_path)
    if "DB_URI" in env_values:
        return env_values["DB_URI"]
    raise ValueError("DB_URI not provided. Set --db-uri, DB_URI env var, or .env file.")


def parse_start_date(value: str) -> datetime:
    return datetime.strptime(value, "%d-%m-%Y")


def stringify_id(doc: dict[str, Any]) -> dict[str, Any]:
    if "_id" in doc:
        doc = dict(doc)
        doc["_id"] = str(doc["_id"])
    return doc


def fetch_documents(
    collection,
    date_field: str,
    start_dt: datetime,
    end_dt: datetime,
    filter_in_db: bool,
    limit: int | None,
) -> list[dict[str, Any]]:
    query = {}
    if filter_in_db:
        query = {date_field: {"$gte": start_dt, "$lte": end_dt}}
    cursor = collection.find(query)
    if limit is not None:
        cursor = cursor.limit(limit)
    return [stringify_id(doc) for doc in cursor]


def filter_dataframe(
    df: pl.DataFrame,
    date_field: str,
    start_dt: datetime,
    end_dt: datetime,
    date_format: str | None,
) -> pl.DataFrame:
    if date_field not in df.columns:
        return df
    if df.schema.get(date_field) == pl.Utf8:
        if date_format:
            df = df.with_columns(
                pl.col(date_field)
                .str.strptime(pl.Datetime, format=date_format, strict=False)
                .alias(date_field)
            )
        else:
            df = df.with_columns(
                pl.col(date_field)
                .str.strptime(pl.Datetime, strict=False)
                .alias(date_field)
            )
    if df.schema.get(date_field) == pl.Date:
        df = df.with_columns(pl.col(date_field).cast(pl.Datetime))
    if df.schema.get(date_field) == pl.Datetime:
        return df.filter(
            (pl.col(date_field) >= start_dt) & (pl.col(date_field) <= end_dt)
        )
    return df


def to_polars(docs: Iterable[dict[str, Any]]) -> pl.DataFrame:
    docs_list = list(docs)
    if not docs_list:
        return pl.DataFrame()
    return pl.from_dicts(docs_list)


def save_frame(df: pl.DataFrame, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        df.write_csv(path)
    else:
        df.write_parquet(path)


def build_config(args: argparse.Namespace) -> FetchConfig:
    db_uri = resolve_db_uri(args.db_uri)
    collections = {
        "forecast": args.collections[0],
        "schedule": args.collections[1],
        "actual": args.collections[2],
    }
    start_dt = parse_start_date(args.start_date)
    end_dt = datetime.now()
    return FetchConfig(
        db_uri=db_uri,
        database=args.database,
        collections=collections,
        date_field=args.date_field,
        start_dt=start_dt,
        end_dt=end_dt,
        filter_in_db=args.filter_in_db,
        date_format=args.date_format,
        output_dir=args.output_dir,
        output_format=args.format,
        limit=args.limit,
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)

    client = MongoClient(config.db_uri)
    db = client.get_database(config.database) if config.database else client.get_default_database()
    if db is None:
        raise ValueError("Database name not found in URI; pass --database explicitly.")

    for label, collection_name in config.collections.items():
        collection = db[collection_name]
        docs = fetch_documents(
            collection,
            config.date_field,
            config.start_dt,
            config.end_dt,
            config.filter_in_db,
            config.limit,
        )
        df = to_polars(docs)
        df = filter_dataframe(
            df,
            config.date_field,
            config.start_dt,
            config.end_dt,
            config.date_format,
        )
        filename = f"{label}_from_{config.start_dt.strftime('%d%m%Y')}.{config.output_format}"
        save_frame(df, config.output_dir / filename, config.output_format)


if __name__ == "__main__":
    main()
