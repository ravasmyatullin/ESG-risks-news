"""Data cleaning: unicode normalization, date parsing, null removal."""
import re
import unicodedata
from pathlib import Path

import pandas as pd

from src.config import load_config, get_root
from src.utils.io import save_parquet

# Regex for the known typo: DD.MM,YYYY → DD.MM.YYYY
_TYPO_DATE_RE = re.compile(r"(\d{2}\.\d{2}),(\d{4})")

# Date formats to try for the labeled dataset
_DATE_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%d.%m.%Y",
]


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _fix_date_typo(date_str: str) -> str:
    return _TYPO_DATE_RE.sub(r"\1.\2", str(date_str))


def _parse_date(date_str: str) -> str | None:
    """Return YYYY-MM-DD string or None if unparseable."""
    date_str = _fix_date_typo(str(date_str).strip())
    for fmt in _DATE_FORMATS:
        try:
            return pd.to_datetime(date_str, format=fmt).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            continue
    # Last resort: let pandas guess
    try:
        return pd.to_datetime(date_str).strftime("%Y-%m-%d")
    except Exception:
        return None


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Normalize text columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda x: _normalize_text(str(x)) if pd.notna(x) else x)

    # Parse dates
    df["date"] = df["date"].apply(_parse_date)

    # Drop rows with null text or date
    before = len(df)
    df = df.dropna(subset=["text", "date"])
    df = df[df["text"].str.strip() != ""]
    dropped = before - len(df)
    if dropped > 0:
        print(f"  Dropped {dropped} rows with null text/date")

    df = df.reset_index(drop=True)
    return df


def run() -> None:
    cfg = load_config()
    root = get_root()

    processed_dir = root / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    # --- Labeled dataset ---
    labeled_path = root / cfg["paths"]["labeled"]
    print(f"Loading labeled: {labeled_path}")
    df_labeled = pd.read_csv(labeled_path)
    print(f"  Raw: {len(df_labeled)} rows")

    df_labeled_clean = _clean_df(df_labeled)
    out_labeled = processed_dir / "labeled_clean.parquet"
    save_parquet(df_labeled_clean, out_labeled)
    print(f"  Saved: {len(df_labeled_clean)} rows -> {out_labeled}")

    # --- Raw corpus ---
    raw_path = root / cfg["paths"]["raw_corpus"]
    print(f"Loading raw corpus: {raw_path}")
    df_raw = pd.read_csv(raw_path)
    print(f"  Raw: {len(df_raw)} rows")

    df_raw_clean = _clean_df(df_raw)
    out_raw = processed_dir / "raw_clean.parquet"
    save_parquet(df_raw_clean, out_raw)
    print(f"  Saved: {len(df_raw_clean)} rows -> {out_raw}")


if __name__ == "__main__":
    run()
