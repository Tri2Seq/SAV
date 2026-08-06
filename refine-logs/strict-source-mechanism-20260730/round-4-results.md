# Round 4 Results: BiDA Output Stabilization Rejected

## Diagnosis

SAV d7k3 frame EPE grows from `2.10` to `13.91` px. Global scale and affine
correction improve pixel EPE by only `1.38%` and `2.16%`; a small interior
wrong-basin region dominates the late-frame error.

## Official BiDAStabilizer

Using the official robust IGEV stabilizer on Endo-IGEV:

| variant | d6k1 EPE | d6k1 Bad2 | d7k3 EPE | d7k3 Bad2 |
|---|---:|---:|---:|---:|
| Endo-IGEV | 0.60395 | 2.2990 | 6.22503 | 50.5925 |
| zero-shot BiDA | 0.67540 | 3.3031 | 6.21086 | 47.7995 |
| d1--d5 FT, LR 3e-6 | 1.17175 | 11.8901 | 6.53329 | 48.8661 |

Zero-shot stabilization reduces d7k3 Bad2 but hurts d6k1. Supervised
fine-tuning at the final 512-pixel input scale worsens both clips; larger
learning rates collapse. Output-level temporal correction is therefore not
the required mechanism.

The retained direction is frozen IGEV geometry-volume evidence injected into
SAV's correlation embedding before the video update block.

Datasets 8 and 9 were not accessed.
