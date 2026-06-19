import csv
import hashlib
from pathlib import Path
from typing import Any, Optional
from src.config import DATASET_DIR

def resolve_image_path(relative_path_str: str) -> Path:
    """
    Resolves a relative image path (e.g., 'images/sample/case_001/img_1.jpg')
    to an absolute Path object pointing into the dataset folder.
    """
    clean_path = relative_path_str.replace('\\', '/').strip('\'" ')
    return DATASET_DIR / clean_path

def compute_image_sha256(image_path: Path) -> str:
    """
    Computes the SHA256 hash of the image file bytes.
    """
    sha256_hash = hashlib.sha256()
    with open(image_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def read_csv_rows(file_path: Path) -> list[dict[str, str]]:
    """
    Reads a CSV file and returns a list of dicts with stripped whitespace and quotes.
    """
    rows = []
    with open(file_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned_row = {
                (k.strip('\'" ') if k else ""): (v.strip('\'" ') if v is not None else "")
                for k, v in row.items()
            }
            if "" in cleaned_row:
                cleaned_row.pop("")  # Remove any empty key mappings
            rows.append(cleaned_row)
    return rows

def write_csv_rows(file_path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """
    Writes a list of dicts to a CSV file.
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in writerow_dicts(rows, fieldnames):
            writer.writerow(row)

def writerow_dicts(rows: list[dict[str, Any]], fieldnames: list[str]) -> list[dict[str, Any]]:
    """
    Filters dictionary keys to match fieldnames.
    """
    filtered_rows = []
    for row in rows:
        filtered_row = {k: row.get(k, "") for k in fieldnames}
        filtered_rows.append(filtered_row)
    return filtered_rows
