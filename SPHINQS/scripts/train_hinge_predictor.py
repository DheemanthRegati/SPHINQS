"""Train the Stage 2 hinge-region predictors (1D-CNN and BiLSTM + CRF) on ESM-2 650M embeddings."""

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset, random_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from sphinqs.embeddings import extract_embedding_tensor, extract_sequence_from_record, read_fasta  # noqa: E402
from sphinqs.hinge_predictor import HingeBiLSTM, HingeCNN, compute_propensity_tensor  # noqa: E402

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
SEED = 42


def load_sequences(seq_dir: Path | None) -> dict[str, str]:
    """Load FASTA/txt sequences from a directory keyed by filename stem."""
    seqs: dict[str, str] = {}
    if seq_dir is None or not seq_dir.exists():
        return seqs
    for ext in ("*.fasta", "*.fa", "*.txt"):
        for path in seq_dir.glob(ext):
            if ext == "*.txt":
                raw = "".join(
                    ln.strip()
                    for ln in path.read_text(encoding="utf-8").splitlines()
                    if ln.strip() and not ln.strip().startswith(">")
                )
                seqs[path.stem.upper()] = raw
            else:
                for sid, seq in read_fasta(path):
                    seqs[path.stem.upper()] = seq
                    seqs[sid.upper()] = seq
    return seqs


class HingeDataset(Dataset):
    """Dataset pairing ESM-2 650M embeddings + hinge propensity with 0/1 CRF tags."""

    def __init__(
        self,
        annotations_json: Path,
        emb_dir: Path,
        seq_map: dict[str, str],
    ) -> None:
        self.samples: list[tuple[Path, list, str, str]] = []
        data = json.loads(annotations_json.read_text(encoding="utf-8"))
        available = {f.name.upper(): f for f in emb_dir.glob("*.pt")}
        self.seq_map = seq_map

        for pdb_id, ann in data.items():
            if "hinge_region" not in ann:
                continue
            for chain_id, bounds in ann["hinge_region"].items():
                if not bounds:
                    continue
                pdb_u, chain_u = pdb_id.upper(), chain_id.upper()
                path = available.get(f"{pdb_u}_{chain_u}.PT") or available.get(f"{pdb_u}.PT")
                if path:
                    self.samples.append((path, bounds, pdb_u, chain_u))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, bounds, pdb_id, chain_id = self.samples[idx]
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        emb = extract_embedding_tensor(loaded)
        seq_len = emb.size(0)

        seq = (
            extract_sequence_from_record(loaded)
            or self.seq_map.get(f"{pdb_id}_{chain_id}")
            or self.seq_map.get(pdb_id)
        )
        if not seq:
            raise FileNotFoundError(
                f"Sequence missing for {pdb_id}_{chain_id}. Provide --seq-dir with FASTAs "
                "or store 'sequence' inside each .pt file."
            )

        prop = compute_propensity_tensor(seq, expected_len=seq_len)
        features = torch.cat([emb, prop], dim=-1)

        tag_mask = torch.zeros(seq_len, dtype=torch.long)
        if len(bounds) == 2 and isinstance(bounds[0], int):
            s = max(0, min(bounds[0], seq_len - 1))
            e = max(0, min(bounds[1], seq_len - 1))
            tag_mask[s : e + 1] = 1
        elif isinstance(bounds[0], list):
            for b in bounds:
                if len(b) == 2:
                    s = max(0, min(b[0], seq_len - 1))
                    e = max(0, min(b[1], seq_len - 1))
                    tag_mask[s : e + 1] = 1
        return features, tag_mask


def pad_collate_fn(batch):
    embeddings, tags = zip(*batch)
    lengths = torch.tensor([emb.size(0) for emb in embeddings])
    padded_emb = pad_sequence(embeddings, batch_first=True, padding_value=0.0)
    padded_tags = pad_sequence(tags, batch_first=True, padding_value=-1)
    max_len = padded_emb.size(1)
    mask = torch.arange(max_len)[None, :] < lengths[:, None]
    return padded_emb, padded_tags, mask


def compute_dice(preds_list: list[list[int]], targets_flat: torch.Tensor, eps: float = 1e-6) -> float:
    preds_flat = torch.tensor([p for path in preds_list for p in path], device=targets_flat.device)
    inter = (preds_flat * targets_flat).sum().item()
    return (2.0 * inter + eps) / (preds_flat.sum().item() + targets_flat.sum().item() + eps)


def eval_split(model, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for emb, tags, mask in loader:
            emb, tags, mask = emb.to(device), tags.to(device), mask.to(device)
            total_loss += model(emb, tags=tags, mask=mask).item()
            all_preds.extend(model(emb, mask=mask))
            all_targets.append(tags[mask])
    return total_loss / len(loader), compute_dice(all_preds, torch.cat(all_targets))


def train_model(model, name: str, train_loader, val_loader, out_dir: Path, device: torch.device):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_dice = -1.0
    ckpt_path = out_dir / f"{name}.pth"
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for emb, tags, mask in train_loader:
            emb, tags, mask = emb.to(device), tags.to(device), mask.to(device)
            optimizer.zero_grad()
            loss = model(emb, tags=tags, mask=mask)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        val_loss, val_dice = eval_split(model, val_loader, device)
        print(f"[{name}] Epoch {epoch:02d}/{EPOCHS} | Train NLL {avg_train:.4f} | Val NLL {val_loss:.4f} | Val Dice {val_dice:.4f}")
        history.append({"epoch": epoch, "train_loss": avg_train, "val_loss": val_loss, "val_dice": val_dice})

        if val_dice > best_dice + 1e-4:
            best_dice = val_dice
            torch.save(model.state_dict(), ckpt_path)

    pd.DataFrame(history).to_csv(out_dir / f"{name}_metrics.csv", index=False)
    return ckpt_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", required=True, help="Directory of ESM-2 650M .pt embeddings.")
    ap.add_argument("--seq-dir", help="Directory of FASTA/txt files (needed if .pt lacks 'sequence').")
    ap.add_argument(
        "--annotations",
        default=str(REPO_ROOT / "data" / "hinge_predictor" / "hinge_annotations.json"),
    )
    ap.add_argument(
        "--split-csv",
        default=str(REPO_ROOT / "data" / "hinge_predictor" / "hinge_split.csv"),
        help="Recorded split CSV (Train / Test / Validation). Pass '' for a seeded random split.",
    )
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "hinge_predictor"))
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_map = load_sequences(Path(args.seq_dir) if args.seq_dir else None)
    dataset = HingeDataset(Path(args.annotations), Path(args.emb_dir), seq_map)
    if not len(dataset):
        raise SystemExit("No matching samples found in --emb-dir.")

    if args.split_csv and Path(args.split_csv).exists():
        split_lookup = {
            (r["PDB_ID"].upper(), r["Chain"].upper()): r["Split"]
            for r in csv.DictReader(Path(args.split_csv).open(encoding="utf-8"))
        }
        # In the original training script, 'Test' was used for epoch checkpointing
        # and 'Validation' was the 80-protein unseen holdout.
        tr_idx = [i for i, s in enumerate(dataset.samples) if split_lookup.get((s[2], s[3])) == "Train"]
        val_idx = [i for i, s in enumerate(dataset.samples) if split_lookup.get((s[2], s[3])) == "Test"]
        te_idx = [i for i, s in enumerate(dataset.samples) if split_lookup.get((s[2], s[3])) == "Validation"]
        train_ds, val_ds, test_ds = Subset(dataset, tr_idx), Subset(dataset, val_idx), Subset(dataset, te_idx)
    else:
        total = len(dataset)
        test_size = 80
        train_size = int(0.75 * total)
        val_size = total - train_size - test_size
        gen = torch.Generator().manual_seed(SEED)
        train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=pad_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=pad_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=pad_collate_fn)

    models = {"hinge_1d_cnn_esm2": HingeCNN(), "hinge_bilstm_esm2": HingeBiLSTM()}
    summary = []
    for name, model in models.items():
        ckpt = train_model(model, name, train_loader, val_loader, out_dir, device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        hold_loss, hold_dice = eval_split(model, test_loader, device)
        print(f"[{name}] Holdout Loss={hold_loss:.4f} | Holdout Dice={hold_dice:.4f}")
        summary.append({"Model": name, "Holdout_Loss": hold_loss, "Holdout_Dice": hold_dice})

    pd.DataFrame(summary).to_csv(out_dir / "holdout_benchmark.csv", index=False)


if __name__ == "__main__":
    main()
