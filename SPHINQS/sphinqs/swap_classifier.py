"""Stage 1: Binary 3D domain-swapping classifier (SwapCNN on SaProt 650M)."""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SWAP_CKPT = (
    REPO_ROOT / "weights" / "swap_classifier" / "saprot_swap_cnn_natural.pth"
)
DEFAULT_RELIABILITY_JSON = (
    REPO_ROOT / "weights" / "swap_classifier" / "saprot_swap_cnn_reliability.json"
)
DEFAULT_THRESHOLD = 0.5
DEFAULT_MAX_MASKED_FRAC = 1.0


class SwapCNN(nn.Module):
    """Conv1d x2 -> (attention | max) pooling over real residues -> FC head.

    Kept verbatim from the training architecture so checkpoints load and
    reproduce training outputs to machine precision.
    """

    def __init__(
        self,
        input_dim: int = 1280,
        conv_dim: int = 128,
        attn_dim: int = 64,
        dropout: float = 0.3,
        arch: str = "attn",
    ) -> None:
        super().__init__()
        self.arch = arch
        self.conv1 = nn.Conv1d(input_dim, 256, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(256, conv_dim, kernel_size=5, padding=2)
        if arch == "attn":
            self.attn = nn.Sequential(
                nn.Linear(conv_dim, attn_dim),
                nn.Tanh(),
                nn.Linear(attn_dim, 1),
            )
        self.fc1 = nn.Linear(conv_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x: [B, L, D]; lengths: [B] true residue counts (None => all real)
        B, L, _ = x.shape
        if lengths is None:
            mask = torch.ones(B, L, dtype=torch.bool, device=x.device)
        else:
            ar = torch.arange(L, device=x.device).unsqueeze(0)
            mask = ar < lengths.unsqueeze(1)  # [B, L]
        m = mask.unsqueeze(1)  # [B, 1, L]

        x = x.transpose(1, 2)  # [B, D, L]
        x = self.dropout(torch.relu(self.conv1(x)))
        # Zero padded positions so conv2's 5-wide window sees zeros past the
        # true end, matching unbatched Conv1d behavior.
        x = x * m
        x = torch.relu(self.conv2(x))  # [B, C, L]
        feats = x.transpose(1, 2)  # [B, L, C]

        if self.arch == "attn":
            scores = self.attn(feats).squeeze(-1)  # [B, L]
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = torch.softmax(scores, dim=1)
            pooled = torch.bmm(weights.unsqueeze(1), feats).squeeze(1)
        else:
            pooled = (
                feats.masked_fill(~mask.unsqueeze(-1), float("-inf"))
                .max(dim=1)
                .values
            )

        h = self.dropout(torch.relu(self.fc1(pooled)))
        h = self.dropout(torch.relu(self.fc2(h)))
        return self.fc3(h)


def load_swap_model(
    device: torch.device, ckpt_path: Path = DEFAULT_SWAP_CKPT
) -> SwapCNN:
    """Load the trained SaProt SwapCNN checkpoint in eval mode."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    conv_dim = state["conv2.weight"].shape[0]
    arch = "attn" if any(k.startswith("attn") for k in state) else "maxpool"
    model = SwapCNN(conv_dim=conv_dim, arch=arch).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_platt_coef(
    reliability_path: Path = DEFAULT_RELIABILITY_JSON,
) -> Optional[tuple[float, float]]:
    """Return (a, b) such that P = sigmoid(a * logit(raw) + b)."""
    if not reliability_path.exists():
        return None
    data = json.loads(reliability_path.read_text(encoding="utf-8"))
    coef = data.get("platt_coef")
    return (float(coef["a"]), float(coef["b"])) if coef else None


def calibrate_platt(
    raw: np.ndarray, coef: Optional[tuple[float, float]]
) -> np.ndarray:
    """Map raw weighted scores to Platt-calibrated probabilities."""
    if coef is None:
        return np.full_like(raw, np.nan, dtype=float)
    a, b = coef
    eps = 1e-6
    q = np.clip(raw, eps, 1.0 - eps)
    return 1.0 / (1.0 + np.exp(-(a * np.log(q / (1.0 - q)) + b)))


def masked_fraction(rec: dict, emb: torch.Tensor) -> Optional[float]:
    """Compute fraction of residues whose 3Di token was pLDDT-masked."""
    n = rec.get("n_masked")
    if n is None:
        return None
    length = rec.get("embedding_length") or emb.shape[0]
    return float(n) / float(length) if length else None


@torch.no_grad()
def predict_swap(
    model: SwapCNN,
    records: list[tuple[str, dict]],
    device: torch.device,
    threshold: float = DEFAULT_THRESHOLD,
    max_masked_frac: float = DEFAULT_MAX_MASKED_FRAC,
    platt_coef: Optional[tuple[float, float]] = None,
    batch_size: int = 16,
) -> list[dict]:
    """Score SaProt embeddings and return raw scores, calibrated probs, and calls."""
    if not records:
        return []

    ids: list[str] = []
    embs: list[torch.Tensor] = []
    fracs: list[Optional[float]] = []

    for seq_id, rec in records:
        emb = rec["embedding"].float()
        ids.append(seq_id)
        embs.append(emb)
        fracs.append(masked_fraction(rec, emb))

    raw = np.zeros(len(ids), dtype=float)
    order = sorted(range(len(ids)), key=lambda k: embs[k].shape[0])
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        lens = torch.tensor([embs[k].shape[0] for k in idx], dtype=torch.long)
        x = torch.zeros(len(idx), int(lens.max()), embs[0].shape[1])
        for j, k in enumerate(idx):
            x[j, : embs[k].shape[0]] = embs[k]
        logits = model(x.to(device), lens.to(device))
        for j, k in enumerate(idx):
            raw[k] = float(torch.sigmoid(logits[j]).cpu())

    probs = calibrate_platt(raw, platt_coef)
    results = []
    for seq_id, r, p, f in zip(ids, raw, probs, fracs):
        if f is not None and f >= max_masked_frac:
            call = "withheld_no_structure"
        else:
            call = "swapper" if r >= threshold else "not_swapper"
        results.append(
            {
                "id": seq_id,
                "raw_score": round(float(r), 6),
                "calibrated_probability": None if np.isnan(p) else round(float(p), 6),
                "masked_frac": None if f is None else round(float(f), 4),
                "call": call,
            }
        )
    return results
