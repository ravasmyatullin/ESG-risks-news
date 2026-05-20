"""Day 7 — RuBERT sentiment fine-tune (3-class: ПОЗ / НЕГ / НЕЙТ).

Architecture : blanchefort/rubert-base-cased-sentiment + Linear(768 → 3) on [CLS]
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

HF_ID      = "blanchefort/rubert-base-cased-sentiment"
MAX_LEN    = 512
SEED       = 42
SENT_TO_INT = {"ПОЗ": 0, "НЕГ": 1, "НЕЙТ": 2}
INT_TO_SENT = {v: k for k, v in SENT_TO_INT.items()}


# ── Head-tail truncation ──────────────────────────────────────────────────────

def encode_head_tail(tokenizer, text: str, max_len: int = MAX_LEN) -> dict:
    ids    = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    budget = max_len - 2
    if len(ids) <= budget:
        head, tail = ids, []
    else:
        half = budget // 2
        head = ids[:half]
        tail = ids[-(budget - half):]
    full    = [tokenizer.cls_token_id] + head + tail + [tokenizer.sep_token_id]
    pad_len = max_len - len(full)
    input_ids      = full + [tokenizer.pad_token_id] * pad_len
    attention_mask = [1] * len(full) + [0] * pad_len
    return {
        "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


# ── Dataset ───────────────────────────────────────────────────────────────────

class SentimentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = MAX_LEN):
        self.texts     = (df["title"].fillna("") + "\n" + df["text"].fillna("")).tolist()
        self.labels    = [SENT_TO_INT[s] for s in df["sentiment"].values]
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):  return len(self.labels)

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

class RuBERTSentiment(nn.Module):
    def __init__(self, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.bert       = AutoModel.from_pretrained(HF_ID)
        hidden          = self.bert.config.hidden_size  # 768
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, input_ids, attention_mask, **kwargs):
        out    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0]  # [CLS]
        return self.classifier(self.dropout(pooled))


# ── Class weights ─────────────────────────────────────────────────────────────

def compute_class_weights(labels: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    counts  = np.bincount(labels, minlength=num_classes).astype(float)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float)


# ── Training helpers ──────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, criterion, device,
                    max_grad_norm=1.0):
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        loss = criterion(logits, batch["labels"].to(device))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        loss = criterion(logits, batch["labels"].to(device))
        total_loss += loss.item()
        all_preds.extend(logits.argmax(dim=-1).cpu().numpy())
        all_labels.extend(batch["labels"].numpy())
    preds    = np.array(all_preds)
    labels   = np.array(all_labels)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return total_loss / len(loader), macro_f1, preds


# ── Smoke test ────────────────────────────────────────────────────────────────

def smoke_test(n_samples: int = 20, device: str | None = None) -> None:
    print("=== Smoke test: RuBERT Sentiment ===")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    set_seed(SEED)
    root = get_root()

    tv     = load_parquet(root / "data" / "splits" / "train_val_with_folds.parquet")
    sample = tv.sample(n=n_samples, random_state=SEED).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(HF_ID)
    ds = SentimentDataset(sample, tokenizer, max_len=128)
    dl = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_fn)

    model     = RuBERTSentiment(num_classes=3).to(device)
    weights   = compute_class_weights(np.array([SENT_TO_INT[s] for s in sample["sentiment"]]))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(dl)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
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
        assert not torch.isnan(loss), "NaN loss!"
        loss.backward()
        optimizer.step()
        scheduler.step()

    print(f"First batch loss: {loss0:.4f}")
    print(f"Last  batch loss: {loss.item():.4f}")
    print("Smoke test PASSED.")


# ── 5-fold CV ─────────────────────────────────────────────────────────────────

def run_cv(device=None, output_dir=None, epochs=4, batch_size=16,
           lr=2e-5, warmup_ratio=0.1, weight_decay=0.01):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if output_dir is None:
        output_dir = get_root() / "models" / "rubert_sentiment_cv"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    root = get_root()
    tv   = load_parquet(root / "data" / "splits" / "train_val_with_folds.parquet")

    tokenizer    = AutoTokenizer.from_pretrained(HF_ID)
    fold_metrics = []
    oof_preds    = np.full(len(tv), -1)
    best_cv_f1, best_fold = -1, -1

    for fold in range(5):
        print(f"\n{'='*50}\nFOLD {fold}\n{'='*50}")
        set_seed(SEED + fold)

        train_df = tv[tv["cv_fold"] != fold].reset_index(drop=True)
        val_df   = tv[tv["cv_fold"] == fold].reset_index(drop=True)

        y_train   = np.array([SENT_TO_INT[s] for s in train_df["sentiment"]])
        weights   = compute_class_weights(y_train)
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))

        train_dl = DataLoader(SentimentDataset(train_df, tokenizer),
                              batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_dl   = DataLoader(SentimentDataset(val_df, tokenizer),
                              batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        model     = RuBERTSentiment(num_classes=3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        total_steps = len(train_dl) * epochs
        scheduler   = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(warmup_ratio * total_steps)),
            num_training_steps=total_steps,
        )

        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)

        best_epoch_f1, best_epoch = -1, -1
        epoch_history = []

        for epoch in range(epochs):
            tr_loss = train_one_epoch(model, train_dl, optimizer, scheduler, criterion, device)
            vl_loss, vl_f1, val_preds = evaluate(model, val_dl, criterion, device)
            print(f"  Epoch {epoch+1}/{epochs}: train_loss={tr_loss:.4f}  "
                  f"val_loss={vl_loss:.4f}  val_f1={vl_f1:.4f}")
            epoch_history.append({"epoch": epoch+1, "train_loss": tr_loss,
                                   "val_loss": vl_loss, "val_f1": vl_f1})
            if vl_f1 > best_epoch_f1:
                best_epoch_f1, best_epoch = vl_f1, epoch + 1
                torch.save(model.state_dict(), fold_dir / "best_model.pt")
                best_val_preds = val_preds.copy()

        print(f"  Best epoch: {best_epoch}  val_f1={best_epoch_f1:.4f}")
        val_mask = tv["cv_fold"] == fold
        oof_preds[val_mask] = best_val_preds

        fold_metrics.append({"fold": fold, "best_epoch": best_epoch,
                              "val_f1": best_epoch_f1, "history": epoch_history})
        if best_epoch_f1 > best_cv_f1:
            best_cv_f1, best_fold = best_epoch_f1, fold

        del model, optimizer, scheduler, criterion
        if DEVICE := device == "cuda":
            torch.cuda.empty_cache()

    import shutil
    best_dst = get_root() / "models" / "rubert_sentiment_best"
    best_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(output_dir / f"fold_{best_fold}" / "best_model.pt",
                best_dst / "best_model.pt")

    cv_f1s = [m["val_f1"] for m in fold_metrics]
    print(f"\nCV macro-F1: {np.mean(cv_f1s):.4f} ± {np.std(cv_f1s):.4f}")
    print(f"Best fold: {best_fold}  val_f1={best_cv_f1:.4f}")

    return (pd.DataFrame([{"fold": m["fold"], "best_epoch": m["best_epoch"],
                            "val_f1": m["val_f1"]} for m in fold_metrics]),
            oof_preds, fold_metrics)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke_test()
    else:
        print("Full CV — run on Colab (notebooks/day7_rubert_sentiment_colab.ipynb)")
