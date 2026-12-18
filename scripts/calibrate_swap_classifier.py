"""Fit Platt and isotonic calibration on validation scores and evaluate on test."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.calibration import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from sphinqs.swap_classifier import SwapCNN  # noqa: E402


@torch.no_grad()
def score_fold(model: SwapCNN, emb_dir: Path, ids: list[str], device: torch.device, bs: int = 32):
    keep, embs = [], []
    for seq_id in ids:
        p = emb_dir / f"{seq_id}.pt"
        if not p.exists():
            continue
        keep.append(seq_id)
        embs.append(torch.load(p, map_location="cpu", weights_only=False)["embedding"].float())

    order = sorted(range(len(keep)), key=lambda k: embs[k].shape[0])
    out = np.zeros(len(keep))
    for s in range(0, len(order), bs):
        idx = order[s : s + bs]
        lens = torch.tensor([embs[k].shape[0] for k in idx])
        x = torch.zeros(len(idx), int(lens.max()), embs[0].shape[1])
        for j, k in enumerate(idx):
            x[j, : embs[k].shape[0]] = embs[k]
        lg = model(x.to(device), lens.to(device))
        for j, k in enumerate(idx):
            out[k] = float(torch.sigmoid(lg[j]).cpu())
    return keep, out


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    err, n = 0.0, len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            err += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(err)


def reliability(y: np.ndarray, p: np.ndarray, edges: np.ndarray) -> list[dict]:
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if not m.sum():
            continue
        rows.append(
            {
                "band": f"{lo:.2f}-{hi:.2f}",
                "n": int(m.sum()),
                "mean_prob": float(p[m].mean()),
                "actual_swappers": int(y[m].sum()),
                "actual_rate": float(y[m].mean()),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", required=True, help="Directory of SaProt 650M .pt files.")
    ap.add_argument(
        "--ckpt",
        default=str(REPO_ROOT / "weights" / "swap_classifier" / "saprot_swap_cnn_natural.pth"),
    )
    ap.add_argument(
        "--test-npz",
        default=str(REPO_ROOT / "data" / "swap_classifier" / "test_predictions.npz"),
    )
    ap.add_argument(
        "--val-split",
        default=str(REPO_ROOT / "data" / "swap_classifier" / "splits" / "val_split.txt"),
    )
    ap.add_argument(
        "--labels-csv",
        default=str(REPO_ROOT / "data" / "swap_classifier" / "labels.csv"),
    )
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "calibration"))
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = {
        r["id"]: int(r["label"])
        for r in csv.DictReader(Path(args.labels_csv).open(encoding="utf-8"))
    }
    val_ids = [
        ln.strip()[:-3]
        for ln in Path(args.val_split).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    cfg = {
        "conv_dim": state["conv2.weight"].shape[0],
        "arch": "attn" if any(k.startswith("attn") for k in state) else "maxpool",
    }
    model = SwapCNN(input_dim=1280, **cfg).to(device)
    model.load_state_dict(state)
    model.eval()

    vids, vp = score_fold(model, Path(args.emb_dir), val_ids, device)
    vy = np.array([labels[i] for i in vids])

    d = np.load(args.test_npz, allow_pickle=True)
    tids = [str(x)[:-3] if str(x).endswith(".pt") else str(x) for x in d["ids"]]
    ty, tp = d["y_true"].astype(int), d["y_prob"].astype(float)

    eps = 1e-6
    logit = lambda q: np.log(np.clip(q, eps, 1 - eps) / (1 - np.clip(q, eps, 1 - eps)))  # noqa: E731
    platt = LogisticRegression(C=1e6).fit(logit(vp).reshape(-1, 1), vy)
    iso = IsotonicRegression(out_of_bounds="clip").fit(vp, vy)
    cal = {
        "raw": tp,
        "platt": platt.predict_proba(logit(tp).reshape(-1, 1))[:, 1],
        "isotonic": iso.predict(tp),
    }

    for k, q in cal.items():
        print(
            f"{k:10s} Brier={brier_score_loss(ty, q):.5f} "
            f"ECE={ece(ty, q, args.bins):.5f} "
            f"AUPRC={average_precision_score(ty, q):.4f} "
            f"ROC-AUC={roc_auc_score(ty, q):.4f}"
        )

    best = "isotonic" if ece(ty, cal["isotonic"], args.bins) < ece(ty, cal["platt"], args.bins) else "platt"
    edges = np.array([0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    rows = reliability(ty, cal[best], edges)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "test_calibrated.npz",
        ids=np.array(tids),
        y_true=ty,
        y_prob_raw=tp,
        y_prob_platt=cal["platt"],
        y_prob_isotonic=cal["isotonic"],
    )
    (out_dir / "reliability.json").write_text(
        json.dumps(
            {
                "method": best,
                "bins": rows,
                "platt_coef": {
                    "a": float(platt.coef_[0][0]),
                    "b": float(platt.intercept_[0]),
                },
                "brier": {k: float(brier_score_loss(ty, v)) for k, v in cal.items()},
                "ece": {k: float(ece(ty, v, args.bins)) for k, v in cal.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
