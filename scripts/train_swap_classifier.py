"""Train the Stage 1 SaProt SwapCNN classifier on cluster-pure or random splits.

Reproduces the weighted fixed-config natural-split run:
    python scripts/train_swap_classifier.py --emb-dir /path/to/SaProt_650M \
        --split natural --regime weighted \
        --config "arch=maxpool,lr=1e-4,dropout=0.3,conv_dim=128"
"""

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from sphinqs.swap_classifier import SwapCNN  # noqa: E402

INPUT_DIM = 1280
MAX_EPOCHS = 40
PATIENCE = 7
BATCH_SIZE = 64
SEED = 42

GRID = {
    "arch": ["attn", "maxpool"],
    "lr": [1e-4, 3e-4],
    "dropout": [0.3, 0.5],
    "conv_dim": [128, 256],
}


class EmbDataset(Dataset):
    """Lazily loads .pt embeddings or serves them from an in-RAM cache."""

    def __init__(self, files: list[Path], cached=None) -> None:
        self.files = files
        self.cached = cached

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        if self.cached is not None:
            return self.cached[i]
        rec = torch.load(self.files[i], map_location="cpu", weights_only=False)
        return rec["embedding"].float(), int(rec["label"])


def cache_files(files: list[Path], budget_gb: float = 40.0):
    est = sum(f.stat().st_size for f in files) / 1e9
    if est > budget_gb:
        print(f"    (fold ~{est:.0f} GB > {budget_gb:.0f} GB budget -> streaming)")
        return None
    out = []
    for f in files:
        rec = torch.load(f, map_location="cpu", weights_only=False)
        out.append((rec["embedding"].float(), int(rec["label"])))
    print(f"    (cached {len(out)} embeddings in RAM, ~{est:.1f} GB)")
    return out


def collate(batch):
    embs, labels = zip(*batch)
    lengths = torch.tensor([e.shape[0] for e in embs])
    max_len = int(lengths.max())
    x = torch.zeros(len(embs), max_len, INPUT_DIM)
    for j, e in enumerate(embs):
        x[j, : e.shape[0]] = e
    return x, lengths, torch.tensor(labels, dtype=torch.float32)


def split_files(split_dir: Path, emb_dir: Path, split_file: str):
    names = [
        ln.strip()
        for ln in (split_dir / split_file).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    files = [emb_dir / n for n in names]
    have = [f for f in files if f.exists()]
    return have, len(files) - len(have)


def loader_for(files: list[Path], shuffle: bool, workers: int = 4, cached=None):
    w = 0 if cached is not None else workers
    return DataLoader(
        EmbDataset(files, cached),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=w,
        persistent_workers=w > 0,
        pin_memory=True,
    )


def get_probs(model: SwapCNN, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, lengths, y in loader:
            out = model(x.to(device, non_blocking=True), lengths.to(device))
            ps.append(torch.sigmoid(out).squeeze(-1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def best_threshold_mcc(y: np.ndarray, p: np.ndarray):
    best_t, best_m = 0.5, -2.0
    for t in np.unique(p):
        m = matthews_corrcoef(y, (p >= t).astype(int))
        if m > best_m:
            best_m, best_t = m, t
    return float(best_t), float(best_m)


def self_check(device: torch.device) -> None:
    """Verify masked batched inference matches unbatched batch_size=1 exactly."""
    lens = [37, 154, 5, 300]
    seqs = [torch.randn(n, INPUT_DIM) for n in lens]
    for arch in ("attn", "maxpool"):
        torch.manual_seed(0)
        model = SwapCNN(input_dim=INPUT_DIM, conv_dim=128, arch=arch).to(device).eval()
        with torch.no_grad():
            single = torch.cat([model(s.unsqueeze(0).to(device)) for s in seqs])
            x, lengths, _ = collate([(s, 0) for s in seqs])
            batched = model(x.to(device), lengths.to(device))
        diff = (single - batched).abs().max().item()
        print(f"self-check ({arch}): max |unbatched - masked_batched| = {diff:.3e}")
        assert diff < 1e-4, f"Masking check failed for {arch}: diff={diff}"
    print("Masking verified.")


def train_one(cfg, train_loader, val_loader, pos_weight, device, ckpt_path):
    torch.manual_seed(SEED)
    model = SwapCNN(
        input_dim=INPUT_DIM,
        conv_dim=cfg["conv_dim"],
        dropout=cfg["dropout"],
        arch=cfg["arch"],
    ).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auprc, best_epoch, patience_left = -1.0, 0, PATIENCE
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for x, lengths, y in train_loader:
            x = x.to(device, non_blocking=True)
            opt.zero_grad()
            out = model(x, lengths.to(device)).squeeze(-1)
            loss = crit(out, y.to(device))
            loss.backward()
            opt.step()

        yva, pva = get_probs(model, val_loader, device)
        auprc = average_precision_score(yva, pva)
        if auprc > best_auprc:
            best_auprc, best_epoch, patience_left = auprc, epoch, PATIENCE
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_left -= 1
            if patience_left == 0:
                break
    return best_auprc, best_epoch


def parse_config(spec: str) -> dict:
    cfg = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if k not in GRID:
            raise SystemExit(f"Unknown key {k!r}; expected one of {list(GRID)}")
        allowed = GRID[k]
        cast = type(allowed[0])
        val = v if cast is str else cast(v)
        if val not in allowed:
            raise SystemExit(f"{k}={v!r} not in {allowed}")
        cfg[k] = val
    missing = set(GRID) - set(cfg)
    if missing:
        raise SystemExit(f"--config must set every key; missing {sorted(missing)}")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", help="Directory containing SaProt 650M .pt embeddings.")
    ap.add_argument(
        "--split-dir",
        default=str(REPO_ROOT / "data" / "swap_classifier" / "splits"),
        help="Directory containing train_split.txt, val_split.txt, test_split.txt.",
    )
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "swap_classifier"))
    ap.add_argument("--regime", choices=["weighted", "balanced"], default="weighted")
    ap.add_argument("--cache-gb", type=float, default=40.0)
    ap.add_argument(
        "--config",
        default="arch=maxpool,lr=1e-4,dropout=0.3,conv_dim=128",
        help="Model config string, or 'sweep' for the 16-config grid.",
    )
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self_check(device)
    if args.self_check:
        return
    if not args.emb_dir:
        raise SystemExit("--emb-dir is required for training.")

    emb_dir = Path(args.emb_dir)
    split_dir = Path(args.split_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_split = "train_balanced_split.txt" if args.regime == "balanced" else "train_split.txt"
    tr_files, tr_miss = split_files(split_dir, emb_dir, train_split)
    va_files, va_miss = split_files(split_dir, emb_dir, "val_split.txt")
    te_files, te_miss = split_files(split_dir, emb_dir, "test_split.txt")
    print(f"train {len(tr_files)} (missing {tr_miss}) | val {len(va_files)} (missing {va_miss}) | test {len(te_files)} (missing {te_miss})")

    va_cache = cache_files(va_files, budget_gb=args.cache_gb)
    tr_cache = cache_files(tr_files, budget_gb=args.cache_gb)

    tr_labels = (
        np.array([lab for _, lab in tr_cache])
        if tr_cache is not None
        else np.array([torch.load(f, map_location="cpu", weights_only=False)["label"] for f in tr_files])
    )
    n_pos = int(tr_labels.sum())
    n_neg = len(tr_labels) - n_pos
    pw = (
        torch.tensor([1.0])
        if args.regime == "balanced"
        else torch.tensor([n_neg / n_pos], dtype=torch.float32)
    ).to(device)
    print(f"train pos/neg = {n_pos}/{n_neg} | pos_weight = {pw.item():.2f}")

    train_loader = loader_for(tr_files, shuffle=True, cached=tr_cache)
    val_loader = loader_for(va_files, shuffle=False, cached=va_cache)
    test_loader = loader_for(te_files, shuffle=False)

    combos = (
        [dict(zip(list(GRID), c)) for c in itertools.product(*(GRID[k] for k in GRID))]
        if args.config == "sweep"
        else [parse_config(args.config)]
    )

    best = None
    for i, cfg in enumerate(combos, 1):
        ckpt = out_dir / f"_tmp_{args.regime}_{i}.pth"
        t0 = time.time()
        auprc, epoch = train_one(cfg, train_loader, val_loader, pw, device, ckpt)
        print(f"[{i}/{len(combos)}] {cfg} val_auprc={auprc:.4f} ep={epoch} ({(time.time()-t0)/60:.1f}m)")
        if best is None or auprc > best[0]:
            if best is not None:
                best[1].unlink(missing_ok=True)
            best = [auprc, ckpt, cfg]
        else:
            ckpt.unlink(missing_ok=True)

    _, ckpt, cfg = best
    final_ckpt = out_dir / f"saprot_{args.regime}_cnn_best.pth"
    ckpt.replace(final_ckpt)

    model = SwapCNN(
        input_dim=INPUT_DIM,
        conv_dim=cfg["conv_dim"],
        dropout=cfg["dropout"],
        arch=cfg["arch"],
    ).to(device)
    model.load_state_dict(torch.load(final_ckpt, map_location=device, weights_only=False))

    yva, pva = get_probs(model, val_loader, device)
    yte, pte = get_probs(model, test_loader, device)
    thr, val_mcc = best_threshold_mcc(yva, pva)
    pred = (pte >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    print(
        f"Test: AUPRC={average_precision_score(yte, pte):.4f} "
        f"ROC-AUC={roc_auc_score(yte, pte):.4f} "
        f"@thr={thr:.4f} (val MCC={val_mcc:.4f}) "
        f"P={precision_score(yte, pred, zero_division=0):.4f} "
        f"R={recall_score(yte, pred, zero_division=0):.4f} "
        f"F1={f1_score(yte, pred, zero_division=0):.4f} "
        f"MCC={matthews_corrcoef(yte, pred):.4f} (tn={tn}, fp={fp}, fn={fn}, tp={tp})"
    )

    np.savez(
        out_dir / "test_predictions.npz",
        ids=np.array([f.stem for f in te_files]),
        y_true=yte,
        y_prob=pte,
    )


if __name__ == "__main__":
    main()
