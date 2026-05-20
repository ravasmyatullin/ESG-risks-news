"""NER masking via Natasha + date regex.

Replaces:
  ORG  → [ORG]
  PER  → [PER]
  LOC  → [LOC]
  dates (YYYY-MM-DD, DD.MM.YYYY, "12 января 2023") → [DATE]

Processes in partitions of 1000 rows with tqdm progress.
Outputs:
  data/processed/ner_masked_labeled.parquet  (599 rows)
  data/processed/ner_masked_raw.parquet      (11 305 rows)
"""
import re
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, get_root
from src.utils.io import save_parquet

# ── date regex ────────────────────────────────────────────────────────────────
_RU_MONTHS = (
    "января|февраля|марта|апреля|мая|июня|"
    "июля|августа|сентября|октября|ноября|декабря"
)
_DATE_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}"             # YYYY-MM-DD
    r"|\d{1,2}\.\d{2}\.\d{4}"        # DD.MM.YYYY
    r"|\d{1,2}\s+(?:" + _RU_MONTHS + r")\s+\d{4}",
    re.IGNORECASE,
)

# ── NER tagger (lazy singleton) ───────────────────────────────────────────────
_segmenter = None
_ner_tagger = None


def _get_tagger():
    global _segmenter, _ner_tagger
    if _segmenter is None:
        from natasha import NewsEmbedding, NewsNERTagger, Segmenter
        _segmenter = Segmenter()
        _ner_tagger = NewsNERTagger(NewsEmbedding())
    return _segmenter, _ner_tagger


def mask_entities(text: str) -> str:
    """Replace NER spans and dates with placeholder tokens."""
    from natasha import Doc

    if not isinstance(text, str) or not text.strip():
        return text

    segmenter, ner_tagger = _get_tagger()

    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_ner(ner_tagger)

    # Replace NER spans right-to-left to preserve character offsets
    spans = sorted(
        (s for s in doc.spans if s.type in ("ORG", "PER", "LOC")),
        key=lambda s: s.start,
        reverse=True,
    )
    result = text
    for span in spans:
        result = result[: span.start] + f"[{span.type}]" + result[span.stop :]

    # Replace dates
    result = _DATE_RE.sub("[DATE]", result)
    return result


def _mask_column(series: pd.Series, desc: str) -> pd.Series:
    """Apply mask_entities to a Series with tqdm."""
    results = []
    for text in tqdm(series, desc=desc, unit="doc"):
        results.append(mask_entities(str(text)) if pd.notna(text) else text)
    return pd.Series(results, index=series.index)


def _process_df(df: pd.DataFrame, partition_size: int = 1000, desc: str = "") -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    masked_titles = []
    masked_texts = []

    for start in range(0, n, partition_size):
        end = min(start + partition_size, n)
        chunk = df.iloc[start:end]
        label = f"{desc} [{start}:{end}]"

        masked_titles.extend(
            _mask_column(chunk["title"].fillna(""), desc=f"{label} title")
        )
        masked_texts.extend(
            _mask_column(chunk["text"].fillna(""), desc=f"{label} text")
        )

    df["title"] = masked_titles
    df["text"] = masked_texts
    return df


def run() -> None:
    cfg = load_config()
    root = get_root()
    processed_dir = root / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    # ── Labeled dataset ───────────────────────────────────────────────────────
    print("=== Masking labeled dataset (599 rows) ===")
    df_labeled = pd.read_parquet(processed_dir / "labeled_clean.parquet")
    df_labeled_masked = _process_df(df_labeled, partition_size=1000, desc="labeled")
    out = processed_dir / "ner_masked_labeled.parquet"
    save_parquet(df_labeled_masked, out)
    print(f"Saved: {out}  ({len(df_labeled_masked)} rows)")

    # ── Raw corpus ────────────────────────────────────────────────────────────
    print("\n=== Masking raw corpus (11 305 rows) ===")
    df_raw = pd.read_parquet(processed_dir / "raw_clean.parquet")
    df_raw_masked = _process_df(df_raw, partition_size=1000, desc="raw")
    out_raw = processed_dir / "ner_masked_raw.parquet"
    save_parquet(df_raw_masked, out_raw)
    print(f"Saved: {out_raw}  ({len(df_raw_masked)} rows)")


if __name__ == "__main__":
    run()
