# The pLDDT masking gate, and what the cheap ablation did and did not show

SaProt reads one `(amino acid, Foldseek 3Di)` token pair per residue. Residues
that ESMFold predicts below pLDDT 70 have the 3Di half replaced by `#`, matching
the low-confidence masking SaProt saw during pretraining on AlphaFold models.
`code/saprot_embgen.py` detects the pLDDT scale per structure — all 57,477
production embeddings record `plddt_scale = 1`, so ESMFold's 0–1 B-factor
convention was identified on every structure and the "mask everything" trap
never fired.

This note covers two things: the gate now in `predict.py`, and a cheap
inference-time ablation of the masking decision itself.

## 1. How much gets masked

Across the 57,477 scorable proteins: mean masked fraction **0.148**, median
0.085. **1,179 (2.05%) are masked at every residue** — for those SaProt receives
no structural information at all.

The masked fraction is label-correlated: positives mean 0.188 against negatives
0.147 (Mann–Whitney p = 6.8e-25). On the test fold **masked fraction alone
predicts the label at ROC-AUC 0.6474**, close to the length-only baseline's
0.672, and the model's score tracks it at Spearman +0.205. Report it alongside
length as a confound.

## 2. Why the gate exists

Performance by masked fraction, natural-split folds, scored with the published
checkpoint:

| masked | val n | val pos | val ROC-AUC | val mean raw | test n | test pos | test ROC-AUC | test mean raw |
|---|---|---|---|---|---|---|---|---|
| 0–5% | 2,688 | 57 | 0.9359 | 0.1245 | 3,308 | 44 | 0.9300 | 0.1272 |
| 5–25% | 4,415 | 117 | 0.8654 | 0.1591 | 4,655 | 123 | 0.8774 | 0.1683 |
| 25–50% | 650 | 23 | 0.8965 | 0.2290 | 660 | 32 | 0.8532 | 0.2397 |
| 50–99% | 282 | 7 | 0.6831 | 0.2760 | 313 | 13 | 0.8110 | 0.3543 |
| 100% | 130 | 3 | 0.7953 | 0.4291 | 278 | 15 | **0.2877** | 0.4955 |

**The accuracy collapse at 100% masked does not reproduce across folds** — test
gives 0.2877, val gives 0.7953, on 15 and 3 positives respectively. Neither
number means anything on its own, and a gate justified by the test figure would
be a threshold tuned on test. It is not the justification.

**What does reproduce on both folds is score inflation.** Mean raw score rises
monotonically with masked fraction on val (0.1245 → 0.4291) and test (0.1272 →
0.4955), and the flag rate at threshold 0.5 rises with it: 9.0% → 43.8% on val,
8.0% → 51.1% on test. A protein that merely folded badly is flagged five to six
times as often as a well-folded one, independent of its label. That is the basis
for the gate: at `masked_frac == 1.0` the structure-aware model is being asked
to score an input with no structure in it, and it answers "swapper" half the
time.

Effect on the test fold: 278 of 9,214 calls withheld. Ungated, those 278 would
have been **142 swapper / 136 not_swapper** — so the gate removes 142 of 1,259
raw flags (11.3% of all flags) from a stratum holding 15 true positives. No
score changes; `--max-masked-frac 2` restores the old behaviour exactly
(verified: max |diff| = 0.0, 278 calls differ, nothing else).

## 3. The cheap ablation — inconclusive

Unmasked embeddings (`plddt_mask=False`, identical code path otherwise) were
regenerated for 1,251 test-fold proteins in three length-matched strata of 417
(median length 247 / 243 / 247), then scored with the same published checkpoint.

| stratum | n | pos | ROC-AUC masked | unmasked | Δ | 95% CI (cluster) | AUPRC masked → unmasked | ρ | calls flipped |
|---|---|---|---|---|---|---|---|---|---|
| H ≥75% masked | 417 | 22 | 0.4545 | 0.7128 | **+0.2582** | [−0.1423, +0.3648] | 0.1432 → 0.0996 | 0.380 | 162 |
| — fully masked only | 278 | 15 | 0.2877 | 0.6565 | **+0.3688** | [−0.1490, +0.4757] | — | — | — |
| M 25–50% masked | 417 | 20 | 0.8162 | 0.8346 | +0.0184 | [−0.0517, +0.0912] | 0.2487 → 0.2402 | 0.830 | 48 |
| L <5% masked (control) | 417 | 11 | 0.9440 | 0.9512 | +0.0072 | [−0.0114, +0.0308] | 0.6767 → 0.6525 | 0.976 | 13 |

CIs are 2,000 cluster-bootstrap draws over the MMseqs2 clusters present in each
stratum (157 / 92 / 278 / 265 clusters).

**Every interval includes zero, so this does not establish that masking costs
accuracy.** The point estimate on the fully-masked subset is large and positive
— +0.37 ROC-AUC from restoring the structural tokens — but 15 positives in 92
clusters cannot resolve it, and AUPRC moves the *opposite* way in stratum H
(0.1432 → 0.0996), i.e. the bulk ranking improves while some positives are
pushed down. Read the direction as a hint worth following, not a result.

Three things the experiment does establish:

- **The pipeline is sound.** The control stratum behaves as near-identity:
  ρ = 0.976, median paired score shift −0.0000, Δ ROC-AUC +0.007 with a CI of
  ±0.02. When little is masked, masked and unmasked embeddings agree, so
  whatever happens in H is caused by the masking and not by the regeneration.
- **Restoring the tokens de-inflates the score**, which is the gate's premise
  seen from the other side. Paired shifts (unmasked − masked): median −0.1126 in
  H, −0.0181 in M, −0.0000 in L. On the fully-masked subset the flag rate falls
  from **51.1% to 25.9%**.
- **The shift that should have hurt, helped.** The checkpoint was trained on
  masked inputs, so unmasked 3Di at low pLDDT is a distribution shift it never
  saw; ROC-AUC nonetheless rose in all three strata. That is a weak argument
  against masking being free, and it is the strongest statement this design
  supports.

## 4. What would settle it

This is an *inference-time sensitivity analysis*, not an ablation of the
training decision. Answering "would a model trained without masking be better"
needs unmasked embeddings for the whole universe (57.5k, ~81 GB) and a retrain
of the identical fixed configuration. Note the power problem survives that
retrain: the stratum where the two designs can differ holds 278 test proteins
and 15 positives, so even a full retrain would likely return a CI spanning zero
on the subgroup that matters. A better-powered design would enrich the test fold
for low-pLDDT positives rather than scale the training set.

## Reproducing this note

```bash
# unmasked embeddings for the strata (structures already on disk)
python <scratch>/gen_unmasked.py            # plddt_mask=False, 1,251 ids, 1.7 GB
python code/predict.py --emb-dir <scratch>/unmasked_emb --max-masked-frac 2 \
       --out unmasked_scores.csv
```

Strata membership, both score columns and the labels are in
`<scratch>/ablation_results.csv` (columns `id, y, raw_masked, raw_unmasked,
frac, embedding_length, stratum`).
