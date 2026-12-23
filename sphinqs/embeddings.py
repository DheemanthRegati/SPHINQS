"""Sequence and structure-aware embedding utilities for SPHINQS.

Supports:
  - Reading FASTA sequences
  - Extracting [L, 1280] tensors from precomputed .pt files
  - Computing ESM-2 650M embeddings (Stage 2: hinge predictor)
  - Computing SaProt 650M AF2 embeddings from predicted/existing PDBs via
    ESMFold + Foldseek 3Di with automatic 0-1 vs 0-100 pLDDT scale detection
    (Stage 1: domain-swap classifier)
"""

import gzip
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

import torch

ESM2_MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
SAPROT_MODEL_NAME = "westlake-repl/SaProt_650M_AF2"
ESMFOLD_MODEL_NAME = "facebook/esmfold_v1"

MAX_RESIDUES = 1022
MIN_RESIDUES = 7
PLDDT_THRESHOLD_100 = 70.0


def read_fasta(fasta_path: Path) -> list[tuple[str, str]]:
    """Parse a FASTA file into a list of (sequence_id, sequence) tuples."""
    entries: list[tuple[str, str]] = []
    cur_id: Optional[str] = None
    chunks: list[str] = []

    with Path(fasta_path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    entries.append((cur_id, "".join(chunks)))
                cur_id = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line)
    if cur_id is not None:
        entries.append((cur_id, "".join(chunks)))
    return entries


def extract_embedding_tensor(loaded: object) -> torch.Tensor:
    """Extract an [L, D] float tensor from common ESM-2 / SaProt .pt formats."""
    if isinstance(loaded, torch.Tensor):
        return loaded.float()
    if isinstance(loaded, dict):
        if "embedding" in loaded:
            return loaded["embedding"].float()
        if "representations" in loaded:
            reps = loaded["representations"]
            key = max(reps.keys()) if all(isinstance(k, int) for k in reps) else list(reps.keys())[0]
            return reps[key].float()
        if "last_hidden_state" in loaded:
            return loaded["last_hidden_state"].float()
    raise ValueError(f"Unsupported .pt embedding format: {type(loaded)}")


def extract_sequence_from_record(loaded: object) -> Optional[str]:
    """Return stored amino acid sequence from a .pt dict if present."""
    if isinstance(loaded, dict):
        for key in ("sequence", "seq", "aa_seq"):
            val = loaded.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def generate_esm2_embeddings(
    sequences: list[tuple[str, str]],
    device: torch.device,
    model_name: str = ESM2_MODEL_NAME,
    out_dir: Optional[Path] = None,
) -> dict[str, dict]:
    """Compute [L, 1280] ESM-2 650M embeddings for (id, sequence) pairs."""
    from transformers import EsmModel, EsmTokenizer

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name).to(device).eval()

    records: dict[str, dict] = {}
    for seq_id, seq in sequences:
        if out_dir is not None and (out_dir / f"{seq_id}.pt").exists():
            rec = torch.load(out_dir / f"{seq_id}.pt", map_location="cpu", weights_only=False)
            records[seq_id] = rec
            continue

        orig_len = len(seq)
        aa = seq[:MAX_RESIDUES]
        enc = tokenizer(aa, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            emb = model(**enc).last_hidden_state[0, 1:-1, :].cpu()

        rec = {
            "embedding": emb,
            "sequence": aa,
            "original_length": orig_len,
            "embedding_length": emb.shape[0],
            "truncated": orig_len > MAX_RESIDUES,
            "model": model_name,
        }
        records[seq_id] = rec
        if out_dir is not None:
            torch.save(rec, out_dir / f"{seq_id}.pt")
    return records


def _fold_sequences_esmfold(
    sequences: list[tuple[str, str]],
    pdb_dir: Path,
    device: torch.device,
    model_name: str = ESMFOLD_MODEL_NAME,
) -> dict[str, Path]:
    """Predict monomeric PDB structures via HuggingFace ESMFold."""
    from transformers import AutoTokenizer, EsmForProteinFolding

    pdb_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmForProteinFolding.from_pretrained(model_name).to(device).eval()

    pdb_paths: dict[str, Path] = {}
    for seq_id, seq in sequences:
        out_pdb = pdb_dir / f"{seq_id}.pdb"
        if out_pdb.exists():
            pdb_paths[seq_id] = out_pdb
            continue
        if len(seq) > 1024:
            # Skipped, not truncated: ESMFold's practical ceiling is 1024 and a
            # truncated fold would give a 3Di string for a different molecule.
            # The id is simply absent from the returned map; callers report it.
            print(
                f"  skipping {seq_id}: length {len(seq)} exceeds ESMFold's "
                "1024-residue ceiling"
            )
            continue
        tokenized = tokenizer([seq], return_tensors="pt", add_special_tokens=False)
        tokenized = {k: v.to(device) for k, v in tokenized.items()}
        with torch.inference_mode():
            output = model(**tokenized)
            pdb_str = model.output_to_pdb(output)[0]
        out_pdb.write_text(pdb_str, encoding="utf-8")
        pdb_paths[seq_id] = out_pdb
    return pdb_paths


def _structural_sequence_from_pdb(
    pdb_path: Path,
    tmpdir: str,
    foldseek_bin: Path,
    get_struc_seq_fn,
    extract_plddt_fn,
    mask: bool = True,
    proc_id: int = 0,
) -> tuple[str, str, int, int]:
    """Run Foldseek on a PDB (or .pdb.gz) with automatic 0-1 vs 0-100 pLDDT scale detection."""
    if pdb_path.name.endswith(".pdb.gz"):
        raw = os.path.join(tmpdir, pdb_path.name[:-3])
        with gzip.open(pdb_path, "rt", encoding="utf-8") as src, open(
            raw, "w", encoding="utf-8"
        ) as dst:
            shutil.copyfileobj(src, dst)
    else:
        raw = str(pdb_path)

    threshold, scale = 0.0, 100
    if mask:
        # ESMFold writes B-factor on 0-1; AlphaFold2 writes 0-100.
        plddt = extract_plddt_fn(raw, "A")
        if plddt.size and plddt.max() <= 1.0:
            threshold, scale = PLDDT_THRESHOLD_100 / 100.0, 1
        else:
            threshold, scale = PLDDT_THRESHOLD_100, 100

    parsed = get_struc_seq_fn(
        str(foldseek_bin),
        raw,
        ["A"],
        process_id=proc_id,
        plddt_mask=mask,
        plddt_threshold=threshold,
    )
    if "A" not in parsed:
        raise RuntimeError(f"Foldseek produced no chain A for {pdb_path.name}")
    aa, struc, combined = parsed["A"]
    return combined, aa, struc.count("#"), scale


def generate_saprot_embeddings(
    sequences: list[tuple[str, str]],
    device: torch.device,
    saprot_repo: Path,
    foldseek_bin: Optional[Path] = None,
    pdb_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    plddt_mask: bool = True,
    model_name: str = SAPROT_MODEL_NAME,
) -> dict[str, dict]:
    """Compute [L, 1280] SaProt 650M AF2 embeddings from structures or sequences."""
    saprot_repo = Path(saprot_repo)
    if foldseek_bin is None:
        foldseek_bin = saprot_repo / "bin" / "foldseek"
    if not foldseek_bin.exists():
        raise FileNotFoundError(
            f"Foldseek binary not found at {foldseek_bin}. "
            "Pass --foldseek-bin or install Foldseek inside --saprot-repo."
        )

    if str(saprot_repo) not in sys.path:
        sys.path.insert(0, str(saprot_repo))
    from utils.foldseek_util import extract_plddt, get_struc_seq  # type: ignore
    from transformers import EsmModel, EsmTokenizer

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Check which sequences still need embeddings
    records: dict[str, dict] = {}
    pending: list[tuple[str, str]] = []
    for seq_id, seq in sequences:
        if out_dir is not None and (out_dir / f"{seq_id}.pt").exists():
            records[seq_id] = torch.load(
                out_dir / f"{seq_id}.pt", map_location="cpu", weights_only=False
            )
        else:
            pending.append((seq_id, seq))

    if not pending:
        return records

    # Resolve PDBs from pdb_dir if provided, or fold with ESMFold
    pdb_map: dict[str, Path] = {}
    missing_pdb: list[tuple[str, str]] = []
    if pdb_dir is not None:
        for seq_id, seq in pending:
            cand_gz = pdb_dir / f"{seq_id}.pdb.gz"
            cand_pdb = pdb_dir / f"{seq_id}.pdb"
            if cand_gz.exists():
                pdb_map[seq_id] = cand_gz
            elif cand_pdb.exists():
                pdb_map[seq_id] = cand_pdb
            else:
                missing_pdb.append((seq_id, seq))
    else:
        missing_pdb = pending

    tmpdir = tempfile.mkdtemp(prefix="sphinqs_saprot_")
    cwd = os.getcwd()
    try:
        if missing_pdb:
            fold_dir = pdb_dir if pdb_dir is not None else Path(tmpdir) / "esmfold_pdbs"
            pdb_map.update(_fold_sequences_esmfold(missing_pdb, fold_dir, device))

        tokenizer = EsmTokenizer.from_pretrained(model_name)
        model = EsmModel.from_pretrained(model_name).to(device).eval()

        os.chdir(tmpdir)
        for i, (seq_id, _) in enumerate(pending):
            if seq_id not in pdb_map:
                continue  # unfoldable (too long); reported by the caller
            combined, aa, n_masked, scale = _structural_sequence_from_pdb(
                pdb_map[seq_id],
                tmpdir,
                foldseek_bin,
                get_struc_seq,
                extract_plddt,
                mask=plddt_mask,
                proc_id=i % 64,
            )
            orig_len = len(aa)
            if orig_len < MIN_RESIDUES:
                raise ValueError(f"{seq_id} length {orig_len} < {MIN_RESIDUES}")
            truncated = orig_len > MAX_RESIDUES
            if truncated:
                combined = combined[: MAX_RESIDUES * 2]
            emb_len = len(combined) // 2

            enc = tokenizer(combined, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.inference_mode():
                emb = model(**enc).last_hidden_state[0, 1:-1, :].cpu()

            rec = {
                "embedding": emb,
                "sequence": aa[:emb_len],
                "original_length": orig_len,
                "embedding_length": emb_len,
                "truncated": truncated,
                "n_masked": n_masked,
                "plddt_scale": scale,
                "plddt_masked": plddt_mask,
                "model": model_name,
            }
            records[seq_id] = rec
            if out_dir is not None:
                torch.save(rec, out_dir / f"{seq_id}.pt")
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmpdir, ignore_errors=True)

    return records
