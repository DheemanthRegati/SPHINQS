"""Two-stage SPHINQS inference pipeline.

Stage 1: Predict 3D domain-swapping propensity with SwapCNN (SaProt 650M).
Stage 2: For predicted swappers (or all proteins when requested), predict
         hinge-region coordinates using 1D-CNN intersect BiLSTM CRF on
         ESM-2 650M embeddings + amino acid hinge propensities.
"""

from pathlib import Path
from typing import Optional

import torch

from .embeddings import extract_embedding_tensor, extract_sequence_from_record
from .hinge_predictor import (
    DEFAULT_BILSTM_CKPT,
    DEFAULT_CNN_CKPT,
    load_hinge_models,
    predict_hinge_consensus,
)
from .swap_classifier import (
    DEFAULT_MAX_MASKED_FRAC,
    DEFAULT_RELIABILITY_JSON,
    DEFAULT_SWAP_CKPT,
    DEFAULT_THRESHOLD,
    load_platt_coef,
    load_swap_model,
    predict_swap,
)


def _format_bounds(bounds: list[list[int]]) -> str:
    if not bounds:
        return "-"
    return "; ".join(f"{s}-{e}" for s, e in bounds)


def run_sphinqs_pipeline(
    saprot_records: Optional[dict[str, dict]] = None,
    esm2_records: Optional[dict[str, dict]] = None,
    sequences: Optional[dict[str, str]] = None,
    stage: str = "both",
    threshold: float = DEFAULT_THRESHOLD,
    max_masked_frac: float = DEFAULT_MAX_MASKED_FRAC,
    predict_all_hinges: bool = False,
    swap_ckpt: Path = DEFAULT_SWAP_CKPT,
    reliability_json: Path = DEFAULT_RELIABILITY_JSON,
    cnn_ckpt: Path = DEFAULT_CNN_CKPT,
    bilstm_ckpt: Path = DEFAULT_BILSTM_CKPT,
    device: Optional[torch.device] = None,
) -> list[dict]:
    """Run Stage 1 (swap classifier), Stage 2 (hinge consensus), or both."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sequences = sequences or {}

    if stage in ("both", "swap") and not saprot_records:
        raise ValueError("SaProt embeddings are required for Stage 1 (swap classifier).")
    if stage in ("both", "hinge") and not esm2_records:
        raise ValueError("ESM-2 embeddings are required for Stage 2 (hinge predictor).")

    rows_by_id: dict[str, dict] = {}

    # --- Stage 1: Binary Domain-Swap Classifier ---
    if stage in ("both", "swap"):
        assert saprot_records is not None
        swap_model = load_swap_model(device, swap_ckpt)
        platt_coef = load_platt_coef(reliability_json)
        ordered = [(k, saprot_records[k]) for k in saprot_records]
        swap_results = predict_swap(
            swap_model,
            ordered,
            device,
            threshold=threshold,
            max_masked_frac=max_masked_frac,
            platt_coef=platt_coef,
        )
        for res in swap_results:
            rows_by_id[res["id"]] = {
                **res,
                "hinge_status": "skipped",
                "hinge_bounds_1idx": "-",
                "hinge_bounds_0idx": "-",
                "hinge_sequences": "-",
            }
    else:
        assert esm2_records is not None
        for seq_id in esm2_records:
            rows_by_id[seq_id] = {
                "id": seq_id,
                "raw_score": None,
                "calibrated_probability": None,
                "masked_frac": None,
                "call": "not_run",
                "hinge_status": "pending",
                "hinge_bounds_1idx": "-",
                "hinge_bounds_0idx": "-",
                "hinge_sequences": "-",
            }

    # --- Stage 2: Hinge Region Consensus (1D-CNN intersect BiLSTM) ---
    if stage in ("both", "hinge"):
        assert esm2_records is not None
        cnn_model, bilstm_model = load_hinge_models(device, cnn_ckpt, bilstm_ckpt)

        for seq_id, row in rows_by_id.items():
            if stage == "both" and not predict_all_hinges and row["call"] != "swapper":
                row["hinge_status"] = f"skipped ({row['call']})"
                continue

            if seq_id not in esm2_records:
                row["hinge_status"] = "missing_esm2_embedding"
                continue

            rec = esm2_records[seq_id]
            emb = extract_embedding_tensor(rec)
            seq = sequences.get(seq_id) or extract_sequence_from_record(rec)
            if not seq:
                raise ValueError(
                    f"Sequence for '{seq_id}' is required to compute amino acid "
                    "hinge propensities. Pass --fasta or --seq, or include "
                    "'sequence' inside the .pt file."
                )

            hinge_out = predict_hinge_consensus(cnn_model, bilstm_model, emb, seq, device)
            b1 = hinge_out["hinge_bounds_1idx"]
            b0 = hinge_out["hinge_bounds_0idx"]
            row["hinge_status"] = "predicted" if b1 else "no_hinge_detected"
            row["hinge_bounds_1idx"] = _format_bounds(b1)
            row["hinge_bounds_0idx"] = _format_bounds(b0)
            row["hinge_sequences"] = (
                "; ".join(hinge_out["hinge_sequences"])
                if hinge_out["hinge_sequences"]
                else "-"
            )

    return list(rows_by_id.values())
