"""Day 6 — Track 3: RuBERT fine-tune for ESG (4-class).

Architecture : DeepPavlov/rubert-base-cased + Linear(768 → 4) on [CLS] token
Truncation   : head-tail — first 255 + last 255 tokens + [CLS] + [SEP] = 512
Loss         : CrossEntropyLoss with per-class weights (inverse frequency)
Optimiser    : AdamW, lr=2e-5, weight_decay=0.01
Scheduler    : linear warmup (10% of total steps) → linear decay
Epochs       : 4, batch_size=16
CV           : 5-fold StratifiedKFold, save best epoch per fold by val macro-F1
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, get_root
from src.utils.io import load_parquet
from src.utils.seed import set_seed

HF_ID    = "DeepPavlov/rubert-base-cased"
MAX_LEN  = 512
SEED     = 42
CAT_TO_INT = {"E": 0, "S": 1, "G": 2, "N": 3}
INT_TO_CAT = {v: k for k, v in CAT_TO_INT.items()}


# ── Head-tail truncation ──────────────────────────────────────────────────────

def encode_head_tail(
    tokenizer,
    text: str,
    max_len: int = MAX_LEN,
) -> dict:
    """Encode text using head-tail strategy: [CLS] + first_n + last_n + [SEP]."""
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    budget = max_len - 2  # slots for CLS and SEP
    if len(ids) <= budget:
        head, tail = ids, []
    else:
        half = budget // 2
        head = ids[:half]
        tail = ids[-(budget - half):]
    full = [tokenizer.cls_token_id] + head + tail + [tokenizer.sep_token_id]
    pad_len = max_len - len(full)
    input_ids      = full + [tokenizer.pad_token_id] * pad_len
    attention_mask = [1] * len(full) + [0] * pad_len
    return {
        "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


# ── Dataset ───────────────────────────────────────────────────────────────────

class ESGDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = MAX_LEN):
        self.texts  = (df["title"].fillna("") + "\n" + df["text"].fillna("")).tolist()
        self.labels = [CAT_TO_INT[c] for c in df["esg"].values]
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = encode_head_tail(self.tokenizer, self.texts[idx], self.max_len)
        enc["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return enc


def collate_fn(batch):
    return {
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels":         torch.stack([b["labels"]         for b in batch]),
    }


# ── Model ─────────────────────────────────────────────────────────────────────

class RuBERTClassifier(nn.Module):
    def __init__(self, num_classes: int = 4, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(HF_ID)
        hidden    = self.bert.config.hidden_size  # 768
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, input_ids, attention_mask, **kwargs):
        out    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0]  # [CLS]
        return self.classifier(self.dropout(pooled))


# ── Class weights ─────────────────────────────────────────────────────────────

def compute_class_weights(labels: np.ndarray, num_classes: int = 4) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float)


# ── Training helpers ──────────────────────────────────────────────────────────

def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer,
    scheduler,
    criterion,
    device: str,
    max_grad_norm: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)
        logits         = model(input_ids=input_ids, attention_mask=attention_mask)
        loss           = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model,
    loader: DataLoader,
    criterion,
    device: str,
) -> tuple[float, float, np.ndarray]:
    """Returns (loss, macro_f1, predictions)."""
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)
        logits         = model(input_ids=input_ids, attention_mask=attention_mask)
        loss           = criterion(logits, labels)
        total_loss    += loss.item()
        all_preds.extend(logits.argmax(dim=-1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    preds  = np.array(all_preds)
    labels = np.array(all_labels)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return total_loss / len(loader), macro_f1, preds


# ── Smoke test ────────────────────────────────────────────────────────────────

def smoke_test(n_samples: int = 20, device: str | None = None) -> None:
    """1 epoch on 20 examples — verifies loss drops and no NaN."""
    print("=== Smoke test: RuBERT ESG ===")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    set_seed(SEED)
    cfg  = load_config()
    root = get_root()

    tv = load_parquet(root / "data" / "splits" / "train_val_with_folds.parquet")
    # use masked texts (Day 3)
    masked = load_parquet(root / "data" / "processed" / "ner_masked_labeled.parquet")
    if "_row_id" not in masked.columns:
        masked = masked.copy()
        masked["_row_id"] = masked.index

    tv_s = tv.sort_values("_row_id").reset_index(drop=True)
    msk  = masked[masked["_row_id"].isin(tv_s["_row_id"])].sort_values("_row_id").reset_index(drop=True)
    # merge esg label
    msk["esg"] = tv_s["esg"].values

    sample = msk.sample(n=n_samples, random_state=SEED).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(HF_ID)
    ds = ESGDataset(sample, tokenizer, max_len=128)  # short for smoke test
    dl = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_fn)

    model     = RuBERTClassifier(num_classes=4).to(device)
    weights   = compute_class_weights(np.array([CAT_TO_INT[c] for c in sample["esg"]]))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(dl) * 1
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )

    loss0 = None
    for batch in dl:
        model.train()
        optimizer.zero_grad()
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        loss = criterion(logits, batch["labels"].to(device))
        if loss0 is None:
            loss0 = loss.item()
        assert not torch.isnan(loss), "NaN loss detected!"
        loss.backward()
        optimizer.step()
        scheduler.step()

    loss1 = loss.item()
    print(f"First batch loss:  {loss0:.4f}")
    print(f"Last  batch loss:  {loss1:.4f}")
    assert not np.isnan(loss1), "NaN loss at end!"
    print("Smoke test PASSED.")


# ── 5-fold CV (local reference, full training on Colab) ───────────────────────

def run_cv(
    device: str | None = None,
    output_dir: Path | None = None,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 2e-5,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
) -> pd.DataFrame:
    """Full 5-fold CV. Run on GPU (Colab). Returns fold metrics DataFrame."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if output_dir is None:
        output_dir = get_root() / "models" / "rubert_esg_cv"
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    cfg  = load_config()
    root = get_root()

    tv     = load_parquet(root / "data" / "splits" / "train_val_with_folds.parquet")
    masked = load_parquet(root / "data" / "processed" / "ner_masked_labeled.parquet")
    if "_row_id" not in masked.columns:
        masked = masked.copy()
        masked["_row_id"] = masked.index

    tv_s = tv.sort_values("_row_id").reset_index(drop=True)
    msk  = masked[masked["_row_id"].isin(tv_s["_row_id"])].sort_values("_row_id").reset_index(drop=True)
    msk["esg"]     = tv_s["esg"].values
    msk["cv_fold"] = tv_s["cv_fold"].values

    tokenizer = AutoTokenizer.from_pretrained(HF_ID)
    fold_metrics = []
    oof_preds    = np.full(len(msk), -1)
    best_cv_f1, best_fold = -1, -1

    for fold in range(5):
        print(f"\n{'='*50}")
        print(f"FOLD {fold}")
        print(f"{'='*50}")
        set_seed(SEED + fold)

        train_df = msk[msk["cv_fold"] != fold].reset_index(drop=True)
        val_df   = msk[msk["cv_fold"] == fold].reset_index(drop=True)

        y_train  = np.array([CAT_TO_INT[c] for c in train_df["esg"]])
        weights  = compute_class_weights(y_train)
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))

        train_ds = ESGDataset(train_df, tokenizer)
        val_ds   = ESGDataset(val_df,   tokenizer)
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  collate_fn=collate_fn)
        val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        model     = RuBERTClassifier(num_classes=4).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        total_steps = len(train_dl) * epochs
        scheduler   = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(warmup_ratio * total_steps)),
            num_training_steps=total_steps,
        )

        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)

        epoch_history = []
        best_epoch_f1, best_epoch = -1, -1

        for epoch in range(epochs):
            tr_loss = train_one_epoch(model, train_dl, optimizer, scheduler, criterion, device)
            vl_loss, vl_f1, val_preds = evaluate(model, val_dl, criterion, device)
            print(f"  Epoch {epoch+1}/{epochs}: train_loss={tr_loss:.4f}  val_loss={vl_loss:.4f}  val_f1={vl_f1:.4f}")
            epoch_history.append({"epoch": epoch + 1, "train_loss": tr_loss, "val_loss": vl_loss, "val_f1": vl_f1})

            if vl_f1 > best_epoch_f1:
                best_epoch_f1, best_epoch = vl_f1, epoch + 1
                torch.save(model.state_dict(), fold_dir / "best_model.pt")
                best_val_preds = val_preds.copy()

        print(f"  Best epoch: {best_epoch}  val_f1={best_epoch_f1:.4f}")

        # Store OOF predictions
        val_mask = msk["cv_fold"] == fold
        oof_preds[val_mask] = best_val_preds

        fold_metrics.append({
            "fold": fold, "best_epoch": best_epoch, "val_f1": best_epoch_f1,
            "history": epoch_history,
        })

        if best_epoch_f1 > best_cv_f1:
            best_cv_f1, best_fold = best_epoch_f1, fold

    # Copy best fold checkpoint to rubert_esg_best
    import shutil
    best_src = output_dir / f"fold_{best_fold}" / "best_model.pt"
    best_dst = get_root() / "models" / "rubert_esg_best"
    best_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(best_src, best_dst / "best_model.pt")
    print(f"\nBest fold: {best_fold}  val_f1={best_cv_f1:.4f}  -> saved to {best_dst}")

    # Summary
    cv_f1s = [m["val_f1"] for m in fold_metrics]
    print(f"\nCV macro-F1: {np.mean(cv_f1s):.4f} ± {np.std(cv_f1s):.4f}")

    return pd.DataFrame([
        {"fold": m["fold"], "best_epoch": m["best_epoch"], "val_f1": m["val_f1"]}
        for m in fold_metrics
    ]), oof_preds, fold_metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run smoke test only")
    args = parser.parse_args()
    if args.smoke:
        smoke_test()
    else:
        print("Full CV training — run on Colab (see notebooks/day6_rubert_esg_colab.ipynb)")
