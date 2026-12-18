# Case studies — SaProt CNN (natural split), threshold 0.5

`raw` is the model output; `P(swap)` is the Platt-calibrated probability
fitted on the validation fold. The call is `raw >= 0.5`.

## Correctly identified swappers (156 of 227)

| PDB | raw | P(swap) | cluster | description |
|---|---|---|---|---|
| `2DXQ` | 0.9993 | **0.781** | 2DXQ | PUTATIVE ACETYLTRANSFERASE FROM AGROBACTERIUM TUMEFA |
| `2G9W` | 0.9992 | **0.764** | 2G9W | CRYSTAL STRUCTURE OF RV1846C, A PUTATIVE TRANSCRIPTI |
| `3HX9` | 0.9985 | **0.693** | 6PLE | STRUCTURE OF HEME-DEGRADER, MHUD (RV3592), FROM  MYC |
| `3FB3` | 0.9985 | **0.687** | 3T90 | CRYSTAL STRUCTURE OF TRYPANOSOMA BRUCEI ACETYLTRANSF |
| `1FR3` | 0.9981 | **0.660** | 1FR3 | THE HIGH RESOLUTION STRUCTURE OF A MOLYBDATE BINDING |
| `1I21` | 0.9970 | **0.594** | 3T90 | CRYSTAL STRUCTURE OF YEAST GNA1 |
| `1I12` | 0.9970 | **0.594** | 3T90 | CRYSTAL STRUCTURE OF SACCHAROMYCES CEREVISIAE GNA1   |
| `1I1D` | 0.9970 | **0.593** | 3T90 | CRYSTAL STRUCTURE OF YEAST GNA1 BOUND TO COA AND GLN |
| `1ML8` | 0.9966 | **0.577** | 1ML8 | — |
| `2OUW` | 0.9964 | **0.568** | 2OUW | CRYSTAL STRUCTURE OF ALKYLHYDROPEROXIDASE AHPD CORE  |
| `2FE7` | 0.9964 | **0.566** | 2FE7 | THE CRYSTAL STRUCTURE OF A PROBABLE N-ACETYLTRANSFER |
| `3MBQ` | 0.9962 | **0.559** | 1SIX | CRYSTAL STRUCTURE OF DEOXYURIDINE 5-TRIPHOSPHATE NUC |
| `1VLA` | 0.9944 | **0.499** | 1ML8 | CRYSTAL STRUCTURE OF HYDROPEROXIDE RESISTANCE PROTEI |
| `3N4G` | 0.9929 | **0.464** | 3MF8 | CRYSTAL STRUCTURE OF NATIVE CG10062 |
| `1SJN` | 0.9925 | **0.456** | 1SIX | MYCOBACTERIUM TUBERCULOSIS DUTPASE COMPLEXED WITH MA |

## Missed swappers (71 of 227)

| PDB | raw | P(swap) | cluster | description |
|---|---|---|---|---|
| `2UZ3` | 0.0051 | 0.002 | 2UZ3 | CRYSTAL STRUCTURE OF THYMIDINE KINASE WITH DTTP FROM |
| `1NX9` | 0.0052 | 0.002 | 1NX9 | — |
| `1MPX` | 0.0083 | 0.002 | 1NX9 | — |
| `3FKJ` | 0.0112 | 0.003 | 3FKJ | CRYSTAL STRUCTURE OF A PUTATIVE PHOSPHOSUGAR ISOMERA |
| `2GED` | 0.0118 | 0.003 | 2GED | SIGNAL RECOGNITION PARTICLE RECEPTOR BETA-SUBUNIT IN |
| `2OTP` | 0.0126 | 0.003 | 5CJ8 | CRYSTAL STRUCTURE OF IMMUNOGLOBULIN-LIKE TRANSCRIPT  |
| `4ZH6` | 0.0245 | 0.005 | 1LPJ | — |
| `3SDO` | 0.0249 | 0.005 | 3SDO | STRUCTURE OF A NITRILOTRIACETATE MONOOXYGENASE FROM  |

## Monellin — held out entirely, both forms present

Six monellin-family proteins in the OOD set, four domain-swapped and two
not. None appear in any training, validation or test fold.

| PDB | truth | raw | P(swap) | call | |
|---|---|---|---|---|---|
| `9MYK` | **swapped** | 0.6864 | 0.065 | swapper | ✓ |
| `5YCW` | **swapped** | 0.6403 | 0.058 | swapper | ✓ |
| `5YCU` | **swapped** | 0.5499 | 0.047 | swapper | ✓ |
| `8TM8` | not swapped | 0.3308 | 0.027 | not swapper | ✓ |
| `5YCT` | not swapped | 0.2895 | 0.025 | not swapper | ✓ |
| `5XFU` | **swapped** | 0.2552 | 0.022 | not swapper | ✗ |

**5 of 6 correct.** Three of four swappers caught, both non-swappers
rejected, `5XFU` missed. For comparison, the random-split model scored every
member of this family between 0.008 and 0.018 and called all six non-swappers.

> Caveat: six proteins is an illustration, not evidence. Across 16 earlier
> models this family's 8 pairwise comparisons ranged from 0/8 to 8/8 by
> chance alone. The cluster-pure pairwise benchmark over all 55 test
> clusters gives macro 0.5898 against a chance value of 0.500.
