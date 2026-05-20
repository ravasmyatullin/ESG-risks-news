"""Stratified holdout + 5-fold CV assignment for labeled data.

Stratification key: esg only (4 classes).
Sanity tables (esg x sentiment) are written to split_stats.json for day_1_report.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import load_config, get_root
from src.utils.io import save_parquet

# Guard: every ESG class must have >= this many members in train+val
# (ensures >= 5 per fold in 5-fold CV)
_MIN_ESG_CLASS_SIZE = 25


def _crosstab_counts(df: pd.DataFrame) -> dict:
    """Return esg x sentiment counts as nested dict."""
    ct = pd.crosstab(df["esg"], df["sentiment"])
    return {esg: {sent: int(ct.loc[esg, sent]) if sent in ct.columns else 0
                  for sent in ["НЕГ", "НЕЙТ", "ПОЗ"]}
            for esg in ct.index}


def run() -> None:
    cfg = load_config()
    root = get_root()

    processed_dir = root / cfg["paths"]["processed_dir"]
    splits_dir = root / cfg["paths"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)

    labeled_clean = processed_dir / "labeled_clean.parquet"
    if not labeled_clean.exists():
        raise FileNotFoundError(f"Run clean.py first: {labeled_clean} not found")

    df = pd.read_parquet(labeled_clean)
    print(f"Loaded labeled_clean: {len(df)} rows")

    seed = cfg["split"]["seed"]
    test_size = cfg["split"]["test_size"]
    n_folds = cfg["split"]["n_cv_folds"]

    # Step 1: holdout 20% test — stratified by esg only
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["esg"], random_state=seed
    )
    train_val = train_val.copy()
    test = test.copy()
    print(f"  train_val: {len(train_val)}  |  test: {len(test)}")

    # Guard: every ESG class must have >= _MIN_ESG_CLASS_SIZE rows in train_val
    esg_counts = train_val["esg"].value_counts()
    too_small = esg_counts[esg_counts < _MIN_ESG_CLASS_SIZE]
    if not too_small.empty:
        raise ValueError(
            f"Stratification unreliable — ESG classes with <{_MIN_ESG_CLASS_SIZE} "
            f"members in train_val (need >= 5 per fold):\n{too_small}"
        )

    # Step 2: assign 5-fold CV IDs inside train_val — stratified by esg
    train_val["cv_fold"] = -1
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(skf.split(train_val, train_val["esg"])):
        train_val.iloc[val_idx, train_val.columns.get_loc("cv_fold")] = fold

    test["cv_fold"] = -1

    # Attach original row index for leakage checking
    train_val["_row_id"] = train_val.index
    test["_row_id"] = test.index

    # Save train_val with folds
    out_train_val = splits_dir / "train_val_with_folds.parquet"
    save_parquet(train_val, out_train_val)
    print(f"  Saved train_val: {out_train_val}")

    # Save test set (full parquet, for evaluation on Day 9)
    out_test = splits_dir / "test.parquet"
    save_parquet(test, out_test)
    print(f"  Saved test: {out_test}")

    # Save test URL list (per TZ spec)
    out_test_ids = splits_dir / "test_ids.txt"
    test["url"].to_csv(out_test_ids, index=False, header=False)
    print(f"  Saved test_ids: {out_test_ids} ({len(test)} URLs)")

    # Build split_stats.json
    # — esg distribution in test and each fold
    # — esg x sentiment crosstab in test and each fold (sanity tables for day_1_report)
    stats: dict = {
        "test": {
            "esg": {k: int(v) for k, v in test["esg"].value_counts().sort_index().items()},
            "esg_x_sentiment": _crosstab_counts(test),
        },
        "folds": {},
    }

    for fold in range(n_folds):
        fold_df = train_val[train_val["cv_fold"] == fold]
        stats["folds"][f"fold_{fold}"] = {
            "_total": len(fold_df),
            "esg": {k: int(v) for k, v in fold_df["esg"].value_counts().sort_index().items()},
            "esg_x_sentiment": _crosstab_counts(fold_df),
        }

    out_stats = splits_dir / "split_stats.json"
    with open(out_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"  Saved stats: {out_stats}")

    # Summary
    fold_sizes = [train_val[train_val["cv_fold"] == f].shape[0] for f in range(n_folds)]
    print(f"  Fold sizes: {fold_sizes}  (min={min(fold_sizes)}, max={max(fold_sizes)})")
    print(f"  ESG in train_val: {esg_counts.sort_index().to_dict()}")


if __name__ == "__main__":
    run()
