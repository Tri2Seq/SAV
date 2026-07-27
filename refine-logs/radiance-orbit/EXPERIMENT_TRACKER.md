# Experiment Tracker — Sampled SCR-DRO

| Run ID | Milestone | Purpose | Variant | Split | Primary metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R001 | M0 | unit interface | adapter/candidate reader | synthetic | identity, channel/sign | MUST | PASS | 9 tests |
| R002 | M0 | integration identity | released SAV + adapter | synthetic clip | max output diff | MUST | PASS | 0.0; 2,048 params |
| R003 | M0 | SceneFlow convention | loader audit | aligned Things | shape/sign/range | MUST | PASS | disparity negative in loader; model target positive |
| R010 | M1 | simple control | global jitter | d1--5/d6--7 stats | statistic error/support | MUST | PASS | held error 0.432 |
| R011 | M1 | existing control | image-plane log gain | d1--5/d6--7 stats | statistic error/support | MUST | PASS | held error 0.360 |
| R012 | M1 | coupling ablation | shared surface field | d1--5/d6--7 stats | statistic error/support | MUST | PASS | held error 0.456 |
| R013 | M1 | proposed environment | view-asymmetric surface orbit | d1--5/d6--7 stats | statistic error/support | MUST | PASS | held error 0.177; support 75.1% |
| R014 | M1 | causal falsifier | shuffled surface transport | d1--5/d6--7 stats | statistic error/support | MUST | PASS | held error 0.343 |
| R020 | M2 | matched baseline | rank-8 augmentation only | one SceneFlow clip | candidate misorder/EPE | MUST | PASS | worst EPE 0.191581 |
| R021 | M2 | mechanism | rank-8 sampled SCR-DRO | one SceneFlow clip | candidate misorder/EPE | MUST | FAIL | 0.009% EPE gain; mechanism rejected |
| R022 | M2b | environment intervention | full surface orbit FT | SCARED d1--7 | EPE/Bad2/DTCE | MUST | FAIL | seed-2 positive; three-seed mean negative |
| R023 | M2b | transport falsifier | shuffled surface orbit FT | SCARED d1--7 | EPE/Bad2/DTCE | MUST | PASS | worse than correct transport at seed 2 |
| R024 | M2b | symmetry ablation | shared-view surface orbit FT | SCARED d1--7 | EPE/Bad2/DTCE | MUST | FAIL | improves 2/3 seeds; fair soup loses all metrics |
| R025 | M2b | prior augmentation | image-plane field FT | SCARED d1--7 | EPE/Bad2/DTCE | MUST | PASS | worse than correct transport at seed 2 |
| R030 | M3 | adapter baseline s0 | adapter FT | d1--5/dev | EPE/Bad2/DTCE | MUST | BLOCKED | waits for M2 |
| R031 | M3 | augmentation s0 | augmentation only | d1--5/dev | EPE/Bad2/DTCE | MUST | BLOCKED | |
| R032 | M3 | method s0 | SCR-DRO | d1--5/dev | EPE/Bad2/DTCE | MUST | BLOCKED | |
| R033 | M3 | falsifier s0 | shuffled SCR-DRO | d1--5/dev | EPE/Bad2/DTCE | MUST | BLOCKED | |
| R034--R037 | M3 | paired seed 1 | same four variants | d1--5/dev | EPE/Bad2/DTCE | MUST | BLOCKED | |
| R040 | M4 | released baseline | SAV | locked SCARED/DRENDS | all endpoints | MUST | BLOCKED | recipe must freeze |
| R041 | M4 | ordinary adaptation | full-core FT | locked SCARED/DRENDS | all endpoints | MUST | BLOCKED | |
| R042 | M4 | parameter control | rank-8 adapter FT | locked SCARED/DRENDS | all endpoints | MUST | BLOCKED | |
| R043 | M4 | augmentation control | augmentation only | locked SCARED/DRENDS | all endpoints | MUST | BLOCKED | |
| R044 | M4 | proposed | SCR-DRO | locked SCARED/DRENDS | all endpoints | MUST | BLOCKED | |
| R045 | M4 | current fallback | single-model soup+LFRP | locked SCARED/DRENDS | all endpoints | MUST | BLOCKED | |
