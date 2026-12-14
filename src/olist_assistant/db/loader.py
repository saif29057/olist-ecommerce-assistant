"""Load the Olist CSV files into a SQLite database (``python -m olist_assistant.db.loader``)."""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from olist_assistant.config import settings
from olist_assistant.db.schema import COLUMN_RENAMES, TABLES

INDEXES = [
    ("orders", "customer_id"),
    ("orders", "order_status"),
    ("orders", "order_purchase_timestamp"),
    ("order_items", "order_id"),
    ("order_items", "product_id"),
    ("order_items", "seller_id"),
    ("order_payments", "order_id"),
    ("order_reviews", "order_id"),
    ("customers", "customer_unique_id"),
    ("products", "product_category_name"),
    ("geolocation", "geolocation_zip_code_prefix"),
]
PRIMARY_KEYS = {
    "orders": "order_id",
    "customers": "customer_id",
    "products": "product_id",
    "sellers": "seller_id",
    "category_translation": "product_category_name",
}


def load(raw_dir: Path, db_path: Path, skip_geolocation: bool = False) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    try:
        for table, meta in TABLES.items():
            if skip_geolocation and table == "geolocation":
                continue
            csv = raw_dir / meta["csv"]
            df = pd.read_csv(csv, encoding="utf-8-sig", dtype={
                "customer_zip_code_prefix": str,
                "seller_zip_code_prefix": str,
                "geolocation_zip_code_prefix": str,
            })
            df = df.rename(columns=COLUMN_RENAMES)
            pk = PRIMARY_KEYS.get(table)
            cols_sql = []
            for col, dtype in df.dtypes.items():
                sql_type = "INTEGER" if dtype.kind in "iu" else "REAL" if dtype.kind == "f" else "TEXT"
                cols_sql.append(f'"{col}" {sql_type}' + (" PRIMARY KEY" if col == pk else ""))
            con.execute(f'CREATE TABLE "{table}" ({", ".join(cols_sql)})')
            df.to_sql(table, con, if_exists="append", index=False, chunksize=20_000)
            print(f"{table:<22} {len(df):>9,} rows")
        for table, col in INDEXES:
            if skip_geolocation and table == "geolocation":
                continue
            con.execute(f'CREATE INDEX IF NOT EXISTS idx_{table}_{col} ON "{table}"("{col}")')
        con.commit()
        con.execute("VACUUM")
    finally:
        con.close()
    print(f"SQLite database written to {db_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=settings.raw_data_dir)
    p.add_argument("--db", type=Path, default=settings.db_path)
    p.add_argument("--skip-geolocation", action="store_true", help="Skip the 1M-row geolocation table")
    a = p.parse_args()
    load(a.raw_dir, a.db, a.skip_geolocation)


if __name__ == "__main__":
    main()
