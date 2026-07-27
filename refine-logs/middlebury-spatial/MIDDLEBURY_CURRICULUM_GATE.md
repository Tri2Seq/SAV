# Middlebury-to-SCARED Curriculum Gate

## Verdict

`claim_supported = partial` for early sample efficiency only. The mechanism is
not selected for further optimization.

At matched SCARED update counts, ordered Middlebury-to-SCARED adaptation
improves every held-development metric at steps 100 and 200:

| target updates | system | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---:|---|---:|---:|---:|---:|---:|
| 100 | direct | 6.0431 | 52.5635 | 4.2050 | 0.07645 | 0.9121 |
| 100 | curriculum | **4.6627** | **49.6421** | **3.0099** | **0.05509** | **0.8315** |
| 200 | direct | 4.6724 | 48.7868 | 3.1474 | 0.05690 | 0.8336 |
| 200 | curriculum | **4.1530** | **47.9397** | **2.6996** | **0.04883** | **0.8222** |

The effect is not durable. At 500 target updates the curriculum is worse than
direct adaptation on all metrics: EPE 4.5347 versus 4.1843.

Middlebury-only spatial adaptation is negative in aggregate. Spatial-only,
temporal-only, surface-radiance, and source-direction-preservation variants do
not explain or rescue the early result. The best projection changes step-200
EPE by less than one percent and remains negative at step 500.

## Supported statement

In this single-seed development study, Middlebury pre-adaptation accelerates
early SCARED fine-tuning under a limited target-update budget. Joint core
updating is required for the observed advantage.

## Unsupported statements

- Middlebury improves converged SCARED accuracy.
- Similar disparity distributions caused the early advantage.
- The source task is retained during SCARED adaptation.
- Source-direction projection is an effective continual-learning mechanism.

The reviewer assigned high confidence to this boundary. Untouched d8k4/d9k4
remain sealed because the development mechanism did not pass the durable
improvement gate.
