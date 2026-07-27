# Quad-PATH Experiment Tracker

| run | milestone | system | split | seed | status | success criterion | notes |
|---|---|---|---|---:|---|---|---|
| R000 | M0 | feature/candidate cache | d1k1+d3k3 | 0 | PASS | parseable cache | 20 frames, 128x64x80 features |
| R001 | M0 | per-frame overfit | d1k1 | 0 | FAIL | >50% loss drop, beat anchor | 96.4% loss drop but zero alternative coverage |
| R002 | M0 | per-frame overfit | d5k3 | 0 | PARTIAL | learn nontrivial correction | EPE 5.292 to 3.512; did not transfer to easy d3k3 |
| R010 | M1 | risk-aware per-frame selector | d1--5/val | 0 | PASS | positive validation EPE | 2.0627 to 2.0379; Bad2 38.26 to 36.22 |
| R011 | M1 | risk-aware per-frame selector | d1--5/val | 1 | PASS | positive validation EPE | best EPE 2.0580 |
| R012 | M1 | risk-aware per-frame selector | d1--5/val | 2 | PASS | positive validation EPE | best EPE 2.0461 |
| R013 | M1 | risk-aware per-frame selector | d1--5/val | 3 | PASS | positive validation EPE | best EPE 2.0608 |
| R020 | M2 | one-step multi-cycle | d1--5/val | 0 | FAIL | beat strongest control by 3% | threshold-3 EPE 2.0435 |
| R021 | M2 | shuffled right-time edge | d1--5/val | 0 | FAIL | destroy recursive gain | threshold-3 EPE 2.0424 |
| R022 | M2 | recursive Quad-PATH | d1--5/val | 0 | PARTIAL | beat controls by 3%, improve Bad2 | threshold-3 EPE 2.0227, Bad2 36.27; only about 1% over controls |
| R030 | M3 | locked d6--7 diagnostic | d6--7 | 0 | FAIL | confirm positive EPE | anchor 0.3342, recursive 0.3379 |
| R031 | M3 | null-mixture diagnostic | d6--7 | 0 | FAIL | protect easy clips | threshold-1 EPE 0.3364 |
| R032 | M3 | exploratory used d8--9 | d8k0--3+d9k0--3 | 0 | FAIL | positive over released anchor | anchor 0.3464, threshold-1 recursive 0.3477 |
| R040 | M1 | selector over adapted anchor | d1--5/val | 0--3 | FAIL | add gain beyond adaptation | all four seeds non-positive |

The original d6--7 confirmation set is no longer clean after R030/R031 and is
therefore labelled a development diagnostic. The reserved d8k4/d9k4 clips were
not read. Quad-PATH is stopped before any untouched evaluation.
