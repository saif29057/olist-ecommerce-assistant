"""Download the Olist Brazilian E-Commerce dataset (9 CSV files) into data/raw/.

Order of attempts:
1. Kaggle via ``kagglehub`` (needs ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY);
2. a public GitHub mirror of the same CSV files.

Source dataset: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce (CC BY-NC-SA 4.0)
"""
from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from olist_assistant.config import settings  # noqa: E402

FILES = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]
MIRROR = (
    "https://raw.githubusercontent.com/Mahin-Farabi/"
    "Olist-Business-Analytics-Pandas-Python-/main/data/"
)


def from_kaggle(dest: Path) -> bool:
    try:
        import kagglehub  # type: ignore
    except ImportError:
        return False
    try:
        path = Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))
    except Exception as exc:  # noqa: BLE001
        print(f"[kaggle] failed: {exc}")
        return False
    for f in FILES:
        shutil.copy(path / f, dest / f)
    return True


def from_mirror(dest: Path) -> None:
    for f in FILES:
        target = dest / f
        if target.exists():
            continue
        print(f"[mirror] {f}")
        urllib.request.urlretrieve(MIRROR + f, target)


def main() -> None:
    dest = settings.raw_data_dir
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / f).exists() for f in FILES):
        print(f"All files already in {dest}")
        return
    if not from_kaggle(dest):
        from_mirror(dest)
    print(f"Done: {dest}")


if __name__ == "__main__":
    main()
