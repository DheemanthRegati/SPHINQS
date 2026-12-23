"""SPHINQS: Swapping Propensity and Hinge Identification from Query Sequence.

Runs the two-stage SPHINQS pipeline:
  1. Binary 3D domain-swapping classifier (SwapCNN on SaProt 650M embeddings)
  2. Hinge-region consensus predictor (1D-CNN intersect BiLSTM CRF on ESM-2 650M
     embeddings + Shingate & Sowdhamini (2012) amino acid hinge propensities)

Examples:
  # End-to-end from FASTA (requires ESMFold + Foldseek/SaProt + ESM-2)
  python predict.py --fasta queries.fasta --saprot-repo /path/to/SaProt --out results.csv

  # Single sequence quick run
  python predict.py --seq MKTIIALSYIFCLVFADY --id query1 --saprot-repo /path/to/SaProt

  # From precomputed .pt embeddings (FASTA supplies sequences for hinge propensity)
  python predict.py --fasta queries.fasta --saprot-dir emb/saprot --esm2-dir emb/esm2 --out results.csv

  # Stage 1 only (domain-swapping probability from SaProt .pt embeddings)
  python predict.py --stage swap --saprot-dir emb/saprot --out swap_calls.csv

  # Stage 2 only (hinge consensus from FASTA + ESM-2 .pt embeddings)
  python predict.py --stage hinge --fasta queries.fasta --esm2-dir emb/esm2 --out hinges.csv
"""

import argparse
import csv
from pathlib import Path

import torch

from sphinqs.embeddings import (
    extract_embedding_tensor,
    extract_sequence_from_record,
    generate_esm2_embeddings,
    generate_saprot_embeddings,
    read_fasta,
)
from sphinqs.pipeline import run_sphinqs_pipeline
from sphinqs.swap_classifier import DEFAULT_MAX_MASKED_FRAC, DEFAULT_THRESHOLD


def _load_pt_file_or_dir(
    single_path: str | None, dir_path: str | None
) -> dict[str, dict]:
    records: dict[str, dict] = {}
    paths = (
        [Path(single_path)]
        if single_path
        else sorted(Path(dir_path).glob("*.pt"))  # type: ignore[arg-type]
    )
    if not paths:
        raise SystemExit("No .pt embedding files found.")
    for p in paths:
        loaded = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict) and "embedding" in loaded:
            records[p.stem] = loaded
        else:
            records[p.stem] = {
                "embedding": extract_embedding_tensor(loaded),
                "sequence": extract_sequence_from_record(loaded),
            }
    return records


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--stage",
        choices=["both", "swap", "hinge"],
        default="both",
        help="Pipeline stage(s) to run (default: both).",
    )
    ap.add_argument("--fasta", help="Query protein FASTA file.")
    ap.add_argument("--seq", help="Single amino acid sequence.")
    ap.add_argument("--id", default="query", help="Sequence ID when using --seq.")

    ap.add_argument("--saprot-emb", help="Precomputed SaProt .pt file (single protein).")
    ap.add_argument("--saprot-dir", help="Directory of precomputed SaProt .pt files.")
    ap.add_argument("--esm2-emb", help="Precomputed ESM-2 .pt file (single protein).")
    ap.add_argument("--esm2-dir", help="Directory of precomputed ESM-2 .pt files.")

    ap.add_argument(
        "--saprot-repo",
        help="Path to cloned SaProt repo (needed only when generating SaProt embeddings).",
    )
    ap.add_argument("--foldseek-bin", help="Path to Foldseek binary (optional override).")
    ap.add_argument("--pdb-dir", help="Directory of existing/cached .pdb(.gz) structures.")
    ap.add_argument("--cache-emb-dir", help="Directory to cache generated .pt embeddings.")

    ap.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Raw score threshold for calling a swapper (default: {DEFAULT_THRESHOLD}).",
    )
    ap.add_argument(
        "--max-masked-frac",
        type=float,
        default=DEFAULT_MAX_MASKED_FRAC,
        help=f"Withhold swapper call when masked_frac >= this value (default: {DEFAULT_MAX_MASKED_FRAC}; pass 2 to disable).",
    )
    ap.add_argument(
        "--predict-all-hinges",
        action="store_true",
        help="Run Stage 2 hinge prediction on all proteins rather than only predicted swappers.",
    )
    ap.add_argument("--out", help="Optional CSV output path.")
    args = ap.parse_args()

    if args.fasta and args.seq:
        raise SystemExit("Pass either --fasta or --seq, not both.")

    seq_list: list[tuple[str, str]] = []
    if args.fasta:
        seq_list = read_fasta(Path(args.fasta))
    elif args.seq:
        seq_list = [(args.id, args.seq.strip())]
    sequences = dict(seq_list)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path(args.cache_emb_dir) if args.cache_emb_dir else None

    # Resolve Stage 1 SaProt embeddings
    saprot_records = None
    if args.stage in ("both", "swap"):
        if args.saprot_emb or args.saprot_dir:
            saprot_records = _load_pt_file_or_dir(args.saprot_emb, args.saprot_dir)
        elif seq_list:
            if not args.saprot_repo:
                raise SystemExit(
                    "--saprot-repo is required to generate SaProt embeddings from sequence, "
                    "or supply precomputed --saprot-emb / --saprot-dir."
                )
            saprot_records = generate_saprot_embeddings(
                seq_list,
                device=device,
                saprot_repo=Path(args.saprot_repo),
                foldseek_bin=Path(args.foldseek_bin) if args.foldseek_bin else None,
                pdb_dir=Path(args.pdb_dir) if args.pdb_dir else None,
                out_dir=(cache_dir / "SaProt_650M") if cache_dir else None,
            )
        else:
            raise SystemExit(
                "Provide --fasta/--seq with --saprot-repo, or --saprot-emb/--saprot-dir."
            )

    # Resolve Stage 2 ESM-2 embeddings
    esm2_records = None
    if args.stage in ("both", "hinge"):
        if args.esm2_emb or args.esm2_dir:
            esm2_records = _load_pt_file_or_dir(args.esm2_emb, args.esm2_dir)
        elif seq_list:
            esm2_records = generate_esm2_embeddings(
                seq_list,
                device=device,
                out_dir=(cache_dir / "ESM2_650M") if cache_dir else None,
            )
        else:
            raise SystemExit(
                "Provide --fasta/--seq, or precomputed --esm2-emb/--esm2-dir."
            )

    rows = run_sphinqs_pipeline(
        saprot_records=saprot_records,
        esm2_records=esm2_records,
        sequences=sequences,
        stage=args.stage,
        threshold=args.threshold,
        max_masked_frac=args.max_masked_frac,
        predict_all_hinges=args.predict_all_hinges,
        device=device,
    )

    # Nothing may vanish silently: an input with no embedding (over ESMFold's
    # 1024-residue ceiling, or absent from --saprot-dir) gets an explicit row.
    scored = {r["id"] for r in rows}
    for seq_id, seq in seq_list:
        if seq_id not in scored:
            rows.append(
                {
                    "id": seq_id,
                    "raw_score": None,
                    "masked_frac": None,
                    "call": (
                        "withheld_too_long"
                        if len(seq) > 1024
                        else "withheld_no_embedding"
                    ),
                    "hinge_status": "skipped",
                    "hinge_bounds_1idx": "-",
                    "hinge_bounds_0idx": "-",
                    "hinge_sequences": "-",
                }
            )

    if not rows:
        raise SystemExit("No proteins processed.")

    w = max(len(r["id"]) for r in rows)
    print(
        f"{'id':{w}s} {'raw':>8s} {'masked':>7s}  "
        f"{'call':22s} {'hinge_1idx':20s} hinge_status"
    )
    for r in rows:
        raw_s = f"{r['raw_score']:8.4f}" if r["raw_score"] is not None else f"{'-':>8s}"
        m_s = (
            f"{r['masked_frac']:7.1%}"
            if r["masked_frac"] is not None
            else f"{'-':>7s}"
        )
        print(
            f"{r['id']:{w}s} {raw_s} {m_s}  "
            f"{r['call']:22s} {r['hinge_bounds_1idx']:20s} {r['hinge_status']}"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} row(s) to {out_path}")


if __name__ == "__main__":
    main()
