# SPHINQS: Swapping Propensity and Hinge Identification from Query Sequence

Official code, pretrained weights, splits, and benchmark results for **SPHINQS**, a two-stage sequence-based machine learning framework for predicting **3D domain swapping** and localizing **hinge regions**.

> **SPHINQS: Enhanced Sequence-Based Prediction of Protein Domain Swapping**  
> Dheemanth Regati\*, Sarthak Ghatkar\*, and Ramanathan Sowdhamini  
> National Centre for Biological Sciences (NCBS-TIFR), IBAB, and Chanakya University

---

## Pipeline Overview

SPHINQS operates in two sequential stages starting from protein sequence:

1. **Stage 1 — Domain-Swapping Classifier (`SwapCNN` on SaProt 650M AF2)**  
   - Sequences are folded with ESMFold, converted to Foldseek 3Di structural tokens, and embedded with **SaProt 650M AF2** (`[L, 1280]`, capped at 1,022 residues).
   - Passed through two 1D convolutions (`1280 → 256 (k=3)` → `256 → 128 (k=5)`), masked max-pooling, and three fully connected layers (`128 → 64 → 32 → 1`) trained on an MMseqs2 cluster-pure split (`splits/natural`) with `pos_weight = 38.69`.
   - Reports the raw sigmoid score (`call = swapper` at `>= 0.5`), a **Platt-calibrated probability**, and a **pLDDT masking validity gate** (calls are withheld as `withheld_no_structure` when 100% of 3Di tokens are masked).
2. **Stage 2 — Hinge-Region Predictor (`1D-CNN ∩ BiLSTM` CRF on ESM-2 650M + Propensity)**  
   - Proteins predicted to swap proceed to per-residue hinge localization.
   - Combines **ESM-2 650M** residue embeddings (`[L, 1280]`) with amino acid hinge propensities from [Shingate & Sowdhamini (2012)](https://doi.org/10.1371/journal.pone.0039305) (`[L, 1]`) into `[L, 1281]` features.
   - Runs both a **1D-CNN + CRF** and a **2-layer BiLSTM + CRF**, taking their **residue-wise intersection (`1D-CNN ∩ BiLSTM`)** as the high-confidence hinge region prediction.

---

## Repository Layout

```text
SPHINQS/
├── predict.py                          # Unified two-stage SPHINQS CLI
├── sphinqs/
│   ├── swap_classifier.py              # Stage 1 SwapCNN, Platt calibration, masking gate
│   ├── hinge_predictor.py              # Stage 2 HingeCNN, HingeBiLSTM, 1D-CNN ∩ BiLSTM consensus
│   ├── embeddings.py                   # FASTA, ESM-2 650M, and ESMFold + Foldseek + SaProt helpers
│   └── pipeline.py                     # End-to-end two-stage orchestration
├── scripts/
│   ├── train_swap_classifier.py        # Reproduce Stage 1 SwapCNN training
│   ├── calibrate_swap_classifier.py    # Fit Platt / isotonic calibration on validation fold
│   └── train_hinge_predictor.py        # Reproduce Stage 2 HingeCNN & HingeBiLSTM training
├── weights/
│   ├── swap_classifier/
│   │   ├── saprot_swap_cnn_natural.pth
│   │   └── saprot_swap_cnn_reliability.json
│   └── hinge_predictor/
│       ├── hinge_1d_cnn_esm2.pth
│       └── hinge_bilstm_esm2.pth
├── data/
│   ├── swap_classifier/                # labels.csv, MMseqs2 clusters, natural splits, test predictions
│   └── hinge_predictor/                # hinge_annotations.json, hinge_split.csv
└── results/                            # Benchmark tables, masking-gate analysis, case studies
```

---

## Installation

```bash
pip install -r requirements.txt
```

- **Inference from precomputed `.pt` embeddings** requires only PyTorch (`numpy<2.0`, `torch`, and `pytorch-crf`—a pure-PyTorch Viterbi fallback is also built in for inference if `pytorch-crf` is absent).
- **End-to-end inference from FASTA/sequences** additionally requires `transformers` (for ESM-2 650M, ESMFold, and SaProt 650M AF2) plus a local [SaProt](https://github.com/westlake-repl/SaProt) checkout containing the `foldseek` binary (`bin/foldseek`).

---

## Usage

### 1. End-to-end from FASTA

```bash
python predict.py \
  --fasta queries.fasta \
  --saprot-repo /path/to/SaProt \
  --cache-emb-dir ./cached_embeddings \
  --out sphinqs_predictions.csv
```

Or for a single sequence:

```bash
python predict.py \
  --seq MKTIIALSYIFCLVFADY \
  --id query1 \
  --saprot-repo /path/to/SaProt
```

### 2. From precomputed `.pt` embeddings

Pass `--fasta` alongside `--esm2-dir` so amino acid hinge propensities are computed directly from sequence (or store `"sequence"` inside each ESM-2 `.pt` file):

```bash
python predict.py \
  --fasta queries.fasta \
  --saprot-dir /path/to/SaProt_650M \
  --esm2-dir /path/to/ESM2_650M \
  --out sphinqs_predictions.csv
```

### 3. Running individual stages

```bash
# Stage 1 only (binary domain-swapping prediction)
python predict.py --stage swap --saprot-dir /path/to/SaProt_650M --out swap_calls.csv

# Stage 2 only (hinge localization on all input proteins)
python predict.py --stage hinge --fasta queries.fasta --esm2-dir /path/to/ESM2_650M --out hinges.csv

# Run both stages and force Stage 2 even on non-swappers
python predict.py --fasta queries.fasta --saprot-dir ... --esm2-dir ... --predict-all-hinges
```

### Important Notes on Stage 1 Outputs & Calibration

- **Raw score vs. calibrated probability:** Because Stage 1 is trained with `pos_weight = 38.69`, raw sigmoid outputs are inflated (`0.5` yields recall `0.6872`, precision `0.1239` on the natural test split). Use `calibrated_probability` (Platt-scaled) whenever false-positive cost matters.
- **pLDDT masking gate:** When generating SaProt embeddings from ESMFold PDBs, `sphinqs/embeddings.py` detects whether B-factors are on a `0–1` (ESMFold) or `0–100` (AlphaFold2) scale per structure before masking below 70. Proteins with `masked_frac >= 1.0` receive `call = withheld_no_structure` (`--max-masked-frac 2` disables this gate). See [results/masking_gate.md](results/masking_gate.md).

---

## Benchmark Summary

### Stage 1: Domain-Swap Classifier (`splits/natural` held-out test, *n* = 9,214, 227 positives)

| Metric | Value | 95% CI (cluster bootstrap) | Baseline |
|---|---|---|---|
| **AUPRC** | **0.3205** | 0.2308 – 0.4165 | 0.0246 (prevalence) |
| **ROC-AUC** | **0.8786** | 0.8400 – 0.9135 | 0.5000 |
| **Balanced Accuracy (@ 0.5)** | **0.7822** | — | 0.5000 |

Full details, calibration reliability tables, pairwise within-family analyses, and case studies are in [results/swap_metrics.md](results/swap_metrics.md), [results/masking_gate.md](results/masking_gate.md), and [results/case_studies.md](results/case_studies.md).

### Stage 2: Hinge Predictor (Held-out Validation & OOD Benchmark)

- **Held-out validation (*n* = 80 chains, [results/hinge_validation_benchmark.csv](results/hinge_validation_benchmark.csv)):**
  - `1D-CNN`: Validation Dice **0.3897** (Loss 55.47)
  - `BiLSTM`: Validation Dice **0.4365** (Loss 35.42)
- **Out-of-distribution benchmark (*n* = 200: 146 positives, 54 negatives, ±7 residue tolerance, [results/hinge_ood_summary.csv](results/hinge_ood_summary.csv)):**

| Model | Sensitivity (TPR %) | Specificity (TNR %) | Balanced Accuracy (%) |
|---|---|---|---|
| `1D-CNN` (Standalone) | 44.52 | 50.00 | 47.26 |
| `BiLSTM` (Standalone) | 43.84 | 51.85 | 47.84 |
| **Consensus (`1D-CNN ∩ BiLSTM`)** | **37.67** | **75.93** | **56.80** |

---

## Reproducing Training

```bash
# Verify SwapCNN masked batching equivalence
python scripts/train_swap_classifier.py --self-check

# Train Stage 1 SwapCNN (requires ~81 GB SaProt_650M embeddings)
python scripts/train_swap_classifier.py --emb-dir /path/to/SaProt_650M

# Fit Platt / isotonic calibration on validation fold
python scripts/calibrate_swap_classifier.py --emb-dir /path/to/SaProt_650M

# Train Stage 2 Hinge 1D-CNN and BiLSTM (requires ESM2_650M embeddings + FASTAs)
python scripts/train_hinge_predictor.py --emb-dir /path/to/ESM2_650M --seq-dir /path/to/fastas
```

---

## Citation

If you use SPHINQS in your research, please cite:

> Regati, D., Ghatkar, S., & Sowdhamini, R. *SPHINQS: Enhanced Sequence-Based Prediction of Protein Domain Swapping.* (Manuscript in preparation).
