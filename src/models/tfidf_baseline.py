"""Track 0: TF-IDF + Logistic Regression baseline via 5-fold CV.

Tasks:
- ESG classification (E/S/G/N)
- Sentiment classification (ПОЗ/НЕГ/НЕЙТ)
- Scale classification (МАЛ/СРЕДН/КРУП)

C is tuned per task on CV mean macro-F1.
Bootstrap CI is computed on concatenated OOF predictions.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from tqdm import tqdm

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, get_root
from src.utils.io import load_parquet, save_parquet
from src.utils.seed import set_seed
from src.preprocessing.lemmatize import lemmatize_joined
from src.evaluation.metrics import bootstrap_macro_f1

C_GRID = [0.1, 0.5, 1.0, 2.0, 5.0]

TASKS = {
    "esg":       {"col": "esg",       "classes": ["E", "G", "N", "S"]},
    "sentiment": {"col": "sentiment",  "classes": ["НЕГ", "НЕЙТ", "ПОЗ"]},
    "scale":     {"col": "scale",      "classes": ["КРУП", "МАЛ", "СРЕДН"]},
}


def _make_text(df: pd.DataFrame) -> pd.Series:
    """Combine title + text, then lemmatize."""
    combined = df["title"].fillna("") + " " + df["text"].fillna("")
    print("  Lemmatizing texts (this takes a few minutes)...")
    return combined.apply(lemmatize_joined)


def _cv_tune_and_predict(
    texts: pd.Series,
    labels: pd.Series,
    folds: pd.Series,
    task_name: str,
) -> tuple[dict, pd.DataFrame]:
    """
    For each C in C_GRID: 5-fold CV, compute mean macro-F1.
    Refit best C to collect OOF predictions.
    Returns (metrics_dict, oof_df).
    """
    n_folds = int(folds.max()) + 1

    # --- tune C ---
    print(f"  [{task_name}] Tuning C in {C_GRID}...")
    c_scores: dict[float, list[float]] = {c: [] for c in C_GRID}

    for c in C_GRID:
        for fold in range(n_folds):
            tr_mask = folds != fold
            va_mask = folds == fold

            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10_000, min_df=2, sublinear_tf=True)
            X_tr = vec.fit_transform(texts[tr_mask])
            X_va = vec.transform(texts[va_mask])

            clf = LogisticRegression(class_weight="balanced", C=c, max_iter=1000, random_state=42)
            clf.fit(X_tr, labels[tr_mask])
            preds = clf.predict(X_va)
            c_scores[c].append(f1_score(labels[va_mask], preds, average="macro", zero_division=0))

    c_means = {c: float(np.mean(v)) for c, v in c_scores.items()}
    best_c = max(c_means, key=c_means.__getitem__)
    print(f"  [{task_name}] Best C={best_c}  CV scores: { {c: round(v,3) for c,v in c_means.items()} }")

    # --- collect OOF predictions with best C ---
    oof_records = []
    fold_f1s = []

    for fold in range(n_folds):
        tr_mask = folds != fold
        va_mask = folds == fold

        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10_000, min_df=2, sublinear_tf=True)
        X_tr = vec.fit_transform(texts[tr_mask])
        X_va = vec.transform(texts[va_mask])

        clf = LogisticRegression(class_weight="balanced", C=best_c, max_iter=1000, random_state=42)
        clf.fit(X_tr, labels[tr_mask])

        preds = clf.predict(X_va)
        probas = clf.predict_proba(X_va)
        fold_f1s.append(f1_score(labels[va_mask], preds, average="macro", zero_division=0))

        va_idx = labels.index[va_mask]
        for i, idx in enumerate(va_idx):
            rec = {
                "idx": idx,
                "y_true": labels[idx],
                "y_pred": preds[i],
                "cv_fold": fold,
            }
            for j, cls in enumerate(clf.classes_):
                rec[f"p_{cls}"] = float(probas[i, j])
            oof_records.append(rec)

    oof_df = pd.DataFrame(oof_records).set_index("idx").sort_index()
    cv_mean = float(np.mean(fold_f1s))
    cv_std = float(np.std(fold_f1s))
    bs_mean, bs_lo, bs_hi = bootstrap_macro_f1(oof_df["y_true"], oof_df["y_pred"])

    metrics = {
        "task": task_name,
        "best_C": best_c,
        "cv_mean_macro_f1": round(cv_mean, 4),
        "cv_std": round(cv_std, 4),
        "bootstrap_mean": round(bs_mean, 4),
        "bootstrap_ci_low": round(bs_lo, 4),
        "bootstrap_ci_high": round(bs_hi, 4),
    }
    print(f"  [{task_name}] CV macro-F1 = {cv_mean:.4f} ± {cv_std:.4f}  "
          f"Bootstrap CI = [{bs_lo:.4f}, {bs_hi:.4f}]")
    return metrics, oof_df


def _plot_confusion(y_true, y_pred, classes, title, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved figure: {out_path}")


def _top_features(texts, labels, classes, n=20) -> dict[str, list[tuple[str, float]]]:
    """Fit a single vectorizer+LR on all data, extract top discriminative features per class."""
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10_000, min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=42)
    clf.fit(X, labels)
    feat_names = np.array(vec.get_feature_names_out())
    result = {}
    for i, cls in enumerate(clf.classes_):
        coefs = clf.coef_[i]
        top_idx = np.argsort(coefs)[-n:][::-1]
        result[cls] = [(feat_names[j], round(float(coefs[j]), 4)) for j in top_idx]
    return result


def run() -> None:
    set_seed(42)
    cfg = load_config()
    root = get_root()

    splits_dir = root / cfg["paths"]["splits_dir"]
    results_dir = root / cfg["paths"]["results_dir"]
    tables_dir = results_dir / "tables"
    preds_dir = results_dir / "predictions"
    figs_dir = results_dir / "figures"
    for d in [tables_dir, preds_dir, figs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    train_val = load_parquet(splits_dir / "train_val_with_folds.parquet")
    print(f"Loaded train_val: {len(train_val)} rows")

    # Lemmatize once for all tasks
    texts = _make_text(train_val)
    folds = train_val["cv_fold"]

    all_metrics = []
    esg_oof_df = None

    for task_name, task_cfg in TASKS.items():
        col = task_cfg["col"]
        labels = train_val[col]
        metrics, oof_df = _cv_tune_and_predict(texts, labels, folds, task_name)
        all_metrics.append(metrics)

        if task_name == "esg":
            esg_oof_df = oof_df
            # Add URL for parquet output
            oof_with_url = oof_df.copy()
            oof_with_url["url"] = train_val.loc[oof_df.index, "url"].values
            # Reorder columns to match spec: url, y_true, y_pred, p_E, p_S, p_G, p_N, cv_fold
            prob_cols = [c for c in oof_with_url.columns if c.startswith("p_")]
            out_cols = ["url", "y_true", "y_pred"] + prob_cols + ["cv_fold"]
            out_cols = [c for c in out_cols if c in oof_with_url.columns]
            save_parquet(oof_with_url[out_cols], preds_dir / "track0_tfidf_esg_cv.parquet")
            print(f"  Saved OOF predictions: track0_tfidf_esg_cv.parquet")

    # Save metrics CSV
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(tables_dir / "track0_tfidf_cv_metrics.csv", index=False)
    print(f"\nSaved metrics: track0_tfidf_cv_metrics.csv")
    print(metrics_df.to_string(index=False))

    # Confusion matrix for ESG (OOF)
    if esg_oof_df is not None:
        _plot_confusion(
            esg_oof_df["y_true"], esg_oof_df["y_pred"],
            classes=TASKS["esg"]["classes"],
            title="TF-IDF Baseline — ESG (5-fold OOF)",
            out_path=figs_dir / "day2_esg_confusion_cv.png",
        )

    # Top features for ESG
    print("\nComputing top discriminative features for ESG...")
    top_feats = _top_features(texts, train_val["esg"], TASKS["esg"]["classes"], n=20)
    return top_feats, metrics_df


if __name__ == "__main__":
    result = run()
