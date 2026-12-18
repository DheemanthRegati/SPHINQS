"""Stage 2: Per-residue hinge-region predictor (1D-CNN intersect BiLSTM CRF on ESM-2 650M)."""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CNN_CKPT = (
    REPO_ROOT / "weights" / "hinge_predictor" / "hinge_1d_cnn_esm2.pth"
)
DEFAULT_BILSTM_CKPT = (
    REPO_ROOT / "weights" / "hinge_predictor" / "hinge_bilstm_esm2.pth"
)

INPUT_DIM = 1281  # 1280 (ESM-2 650M) + 1 (amino acid hinge propensity)
HIDDEN_DIM = 128
DROPOUT_RATE = 0.2
NUM_RECURRENT_LAYERS = 2

# Amino acid hinge propensities from Shingate & Sowdhamini (2012), PLoS ONE 7(7): e39305.
HINGE_PROPENSITY: dict[str, float] = {
    "A": 0.34, "R": -0.09, "N": -0.15, "D": -0.41, "C": 0.15,
    "Q": 0.18, "E": 0.04, "G": -0.66, "H": -0.14, "I": 0.25,
    "L": 0.16, "K": 0.22, "M": -0.72, "F": 0.22, "P": 0.05,
    "S": 0.07, "T": 0.02, "W": 0.09, "Y": 0.27, "V": 0.34,
}


class _PureTorchCRF(nn.Module):
    """Minimal linear-chain CRF matching torchcrf.CRF state_dict keys and Viterbi decoding.

    Used automatically as a fallback if pytorch-crf (torchcrf) is not installed,
    allowing standalone CPU/GPU inference without extra compilation issues.
    """

    def __init__(self, num_tags: int = 2, batch_first: bool = True) -> None:
        super().__init__()
        if not batch_first:
            raise ValueError("_PureTorchCRF only supports batch_first=True")
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        raise NotImplementedError(
            "Install pytorch-crf (`pip install pytorch-crf`) for CRF NLL loss training."
        )

    def decode(
        self, emissions: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> list[list[int]]:
        if mask is None:
            mask = torch.ones(
                emissions.shape[:2], dtype=torch.bool, device=emissions.device
            )
        batch_size, seq_length, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0]  # [B, C]
        history: list[torch.Tensor] = []

        for t in range(1, seq_length):
            broadcast_score = score.unsqueeze(2)  # [B, C, 1]
            broadcast_emission = emissions[:, t].unsqueeze(1)  # [B, 1, C]
            next_score = broadcast_score + self.transitions + broadcast_emission
            next_score, indices = next_score.max(dim=1)  # [B, C]
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, next_score, score)
            history.append(indices)

        score = score + self.end_transitions
        seq_ends = mask.long().sum(dim=1) - 1  # [B]

        best_paths: list[list[int]] = []
        for idx in range(batch_size):
            _, best_last_tag = score[idx].max(dim=0)
            best_tags = [int(best_last_tag.item())]
            end_t = int(seq_ends[idx].item())
            for hist in reversed(history[:end_t]):
                best_tags.append(int(hist[idx][best_tags[-1]].item()))
            best_tags.reverse()
            best_paths.append(best_tags)
        return best_paths


try:
    from torchcrf import CRF as _CRFImpl  # type: ignore
except ImportError:
    _CRFImpl = _PureTorchCRF


class HingeCNN(nn.Module):
    """1D-CNN + CRF per-residue hinge predictor."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_tags: int = 2,
        dropout: float = DROPOUT_RATE,
    ) -> None:
        super().__init__()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.hidden2tag = nn.Linear(hidden_dim, num_tags)
        nn.init.normal_(self.hidden2tag.weight, mean=0.0, std=0.01)
        self.crf = _CRFImpl(num_tags, batch_first=True)

    def forward(
        self,
        x: torch.Tensor,
        tags: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        x = x.permute(0, 2, 1)
        out = self.dropout(self.relu(self.conv1(x)))
        out = self.relu(self.conv2(out))
        out = out.permute(0, 2, 1)
        out = self.dropout(out)
        emissions = self.hidden2tag(out)
        if tags is not None:
            return -self.crf(emissions, tags, mask=mask, reduction="mean")
        return self.crf.decode(emissions, mask=mask)


class HingeBiLSTM(nn.Module):
    """2-layer BiLSTM + CRF per-residue hinge predictor."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_RECURRENT_LAYERS,
        num_tags: int = 2,
        dropout: float = DROPOUT_RATE,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hidden2tag = nn.Linear(hidden_dim * 2, num_tags)
        nn.init.normal_(self.hidden2tag.weight, mean=0.0, std=0.01)
        self.crf = _CRFImpl(num_tags, batch_first=True)

    def forward(
        self,
        x: torch.Tensor,
        tags: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        out, _ = self.lstm(x)
        out = self.dropout(out)
        emissions = self.hidden2tag(out)
        if tags is not None:
            return -self.crf(emissions, tags, mask=mask, reduction="mean")
        return self.crf.decode(emissions, mask=mask)


def compute_propensity_tensor(
    sequence: str, expected_len: Optional[int] = None
) -> torch.Tensor:
    """Map an amino acid sequence directly to a [L, 1] propensity feature tensor."""
    if not sequence:
        raise ValueError("Amino acid sequence is empty; cannot compute hinge propensity.")
    vals = [[HINGE_PROPENSITY.get(aa.upper(), 0.0)] for aa in sequence.strip()]
    tensor = torch.tensor(vals, dtype=torch.float32)
    if expected_len is not None:
        if tensor.size(0) < expected_len:
            pad = torch.zeros(expected_len - tensor.size(0), 1, dtype=torch.float32)
            tensor = torch.cat([tensor, pad], dim=0)
        tensor = tensor[:expected_len]
    return tensor


def mask_to_bounds(mask: list[int], one_indexed: bool = False) -> list[list[int]]:
    """Convert a binary residue mask into contiguous [start, end] hinge intervals."""
    bounds: list[list[int]] = []
    in_hinge = False
    start = -1
    offset = 1 if one_indexed else 0
    for i, val in enumerate(mask):
        if val == 1 and not in_hinge:
            start = i
            in_hinge = True
        elif val == 0 and in_hinge:
            bounds.append([start + offset, (i - 1) + offset])
            in_hinge = False
    if in_hinge:
        bounds.append([start + offset, (len(mask) - 1) + offset])
    return bounds


def load_hinge_models(
    device: torch.device,
    cnn_ckpt: Path = DEFAULT_CNN_CKPT,
    bilstm_ckpt: Path = DEFAULT_BILSTM_CKPT,
) -> tuple[HingeCNN, HingeBiLSTM]:
    """Load both the 1D-CNN and BiLSTM CRF hinge checkpoints in eval mode."""
    cnn = HingeCNN().to(device)
    cnn.load_state_dict(torch.load(cnn_ckpt, map_location=device, weights_only=False))
    cnn.eval()

    bilstm = HingeBiLSTM().to(device)
    bilstm.load_state_dict(
        torch.load(bilstm_ckpt, map_location=device, weights_only=False)
    )
    bilstm.eval()
    return cnn, bilstm


@torch.no_grad()
def predict_hinge_consensus(
    cnn_model: HingeCNN,
    bilstm_model: HingeBiLSTM,
    esm2_embedding: torch.Tensor,
    sequence: str,
    device: torch.device,
) -> dict:
    """Predict hinge regions via 1D-CNN intersect BiLSTM CRF consensus."""
    emb = esm2_embedding.float()
    seq_len = emb.size(0)
    prop = compute_propensity_tensor(sequence, expected_len=seq_len)
    features = torch.cat([emb, prop], dim=-1).unsqueeze(0).to(device)  # [1, L, 1281]
    mask = torch.ones(1, seq_len, dtype=torch.bool, device=device)

    cnn_tags = [int(v) for v in cnn_model(features, mask=mask)[0]]
    bilstm_tags = [int(v) for v in bilstm_model(features, mask=mask)[0]]
    consensus_tags = [1 if (c == 1 and b == 1) else 0 for c, b in zip(cnn_tags, bilstm_tags)]

    bounds_0idx = mask_to_bounds(consensus_tags, one_indexed=False)
    bounds_1idx = mask_to_bounds(consensus_tags, one_indexed=True)
    hinge_seqs = [sequence[s : e + 1] for s, e in bounds_0idx] if sequence else []

    return {
        "length": seq_len,
        "consensus_mask": consensus_tags,
        "hinge_bounds_0idx": bounds_0idx,
        "hinge_bounds_1idx": bounds_1idx,
        "hinge_sequences": hinge_seqs,
        "cnn_bounds_1idx": mask_to_bounds(cnn_tags, one_indexed=True),
        "bilstm_bounds_1idx": mask_to_bounds(bilstm_tags, one_indexed=True),
    }
