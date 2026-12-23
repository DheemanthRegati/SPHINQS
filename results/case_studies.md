# Case studies — SaProt CNN (natural split), threshold 0.5

`raw` is the model output. The call is `raw >= 0.5`.

## Correctly identified swappers (156 of 227)

| PDB | raw | cluster | description |
|---|---|---|---|
| `2DXQ` | 0.9993 | 2DXQ | PUTATIVE ACETYLTRANSFERASE FROM AGROBACTERIUM TUMEFA |
| `2G9W` | 0.9992 | 2G9W | CRYSTAL STRUCTURE OF RV1846C, A PUTATIVE TRANSCRIPTI |
| `3HX9` | 0.9985 | 6PLE | STRUCTURE OF HEME-DEGRADER, MHUD (RV3592), FROM  MYC |
| `3FB3` | 0.9985 | 3T90 | CRYSTAL STRUCTURE OF TRYPANOSOMA BRUCEI ACETYLTRANSF |
| `1FR3` | 0.9981 | 1FR3 | THE HIGH RESOLUTION STRUCTURE OF A MOLYBDATE BINDING |
| `1I21` | 0.9970 | 3T90 | CRYSTAL STRUCTURE OF YEAST GNA1 |
| `1I12` | 0.9970 | 3T90 | CRYSTAL STRUCTURE OF SACCHAROMYCES CEREVISIAE GNA1   |
| `1I1D` | 0.9970 | 3T90 | CRYSTAL STRUCTURE OF YEAST GNA1 BOUND TO COA AND GLN |
| `1ML8` | 0.9966 | 1ML8 | — |
| `2OUW` | 0.9964 | 2OUW | CRYSTAL STRUCTURE OF ALKYLHYDROPEROXIDASE AHPD CORE  |
| `2FE7` | 0.9964 | 2FE7 | THE CRYSTAL STRUCTURE OF A PROBABLE N-ACETYLTRANSFER |
| `3MBQ` | 0.9962 | 1SIX | CRYSTAL STRUCTURE OF DEOXYURIDINE 5-TRIPHOSPHATE NUC |
| `1VLA` | 0.9944 | 1ML8 | CRYSTAL STRUCTURE OF HYDROPEROXIDE RESISTANCE PROTEI |
| `3N4G` | 0.9929 | 3MF8 | CRYSTAL STRUCTURE OF NATIVE CG10062 |
| `1SJN` | 0.9925 | 1SIX | MYCOBACTERIUM TUBERCULOSIS DUTPASE COMPLEXED WITH MA |

## Missed swappers (71 of 227)

| PDB | raw | cluster | description |
|---|---|---|---|
| `2UZ3` | 0.0051 | 2UZ3 | CRYSTAL STRUCTURE OF THYMIDINE KINASE WITH DTTP FROM |
| `1NX9` | 0.0052 | 1NX9 | — |
| `1MPX` | 0.0083 | 1NX9 | — |
| `3FKJ` | 0.0112 | 3FKJ | CRYSTAL STRUCTURE OF A PUTATIVE PHOSPHOSUGAR ISOMERA |
| `2GED` | 0.0118 | 2GED | SIGNAL RECOGNITION PARTICLE RECEPTOR BETA-SUBUNIT IN |
| `2OTP` | 0.0126 | 5CJ8 | CRYSTAL STRUCTURE OF IMMUNOGLOBULIN-LIKE TRANSCRIPT  |
| `4ZH6` | 0.0245 | 1LPJ | — |
| `3SDO` | 0.0249 | 3SDO | STRUCTURE OF A NITRILOTRIACETATE MONOOXYGENASE FROM  |

## Monellin — held out entirely, both forms present

Six monellin-family proteins in the OOD set, four domain-swapped and two
not. None appear in any training, validation or test fold.

| PDB | truth | raw | call | |
|---|---|---|---|---|
| `9MYK` | **swapped** | 0.6864 | swapper | ✓ |
| `5YCW` | **swapped** | 0.6403 | swapper | ✓ |
| `5YCU` | **swapped** | 0.5499 | swapper | ✓ |
| `8TM8` | not swapped | 0.3308 | not swapper | ✓ |
| `5YCT` | not swapped | 0.2895 | not swapper | ✓ |
| `5XFU` | **swapped** | 0.2552 | not swapper | ✗ |

**5 of 6 correct.** Three of four swappers caught, both non-swappers
rejected, `5XFU` missed. For comparison, the random-split model scored every
member of this family between 0.008 and 0.018 and called all six non-swappers.
