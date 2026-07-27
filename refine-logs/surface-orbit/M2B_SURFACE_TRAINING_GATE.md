# M2b Surface-Training Gate

Date: 2026-07-27

## Outcome

**FAIL as a stable learning method. Do not open locked SCARED or DRENDS.**

All runs start from released SAV and use the official 24 training keyframes,
500 steps, the same OneCycle schedule, and the same seed-specific minibatch
order. The surface orbit cycles through strengths 0.15/0.25/0.50.

## Seed-2 Mechanism Matrix

| training intervention | EPE | Bad2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| plain FT | 4.3387 | **45.29%** | 2.8665 | 0.05255 | 0.8144 |
| image-plane field | 4.3646 | 47.08% | 2.9226 | 0.05298 | 0.8205 |
| shuffled surface | 4.3834 | 46.81% | 2.9259 | 0.05341 | 0.8201 |
| shared surface | 3.9833 | 45.42% | 2.6516 | 0.04795 | 0.8148 |
| full asymmetric surface | **3.9805** | 47.41% | **2.6370** | **0.04743** | **0.8113** |

The seed-2 full result improves EPE by 8.25% over plain and beats the
image-plane and shuffled controls. Shared nearly matches full, indicating that
correspondence-preserving surface variation, not view asymmetry alone, is the
plausible mechanism. Full nevertheless regresses Bad2.

## Three-Seed Replication

| seed | plain EPE | shared EPE | paired change | full EPE |
|---:|---:|---:|---:|---:|
| 0 | 4.1843 | 3.8259 | +8.57% | 4.0457 |
| 1 | **3.5234** | 4.0516 | -14.99% | 4.0960 |
| 2 | 4.3387 | 3.9833 | +8.19% | 3.9805 |

Shared improves two seeds but fails badly on the strongest plain seed. Its mean
paired EPE improvement is only 1.54%; full is slightly negative on average.
The required all-seed direction therefore fails.

The final selection rule was frozen before replication: compare equal
s0/s1/s2 soups for both method and plain control. Results are:

| three-seed soup | EPE | Bad2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| plain | **3.7299** | **43.52%** | **2.4254** | **0.04360** | **0.8079** |
| shared surface | 3.9368 | 46.18% | 2.5716 | 0.04635 | 0.8162 |

The fair method soup is worse on every endpoint. A fixed 50/50
plain/full seed-2 midpoint also retained a Bad2 regression and is not selected.

## Decision

The commutation identity and M1 environment analysis survive as scientific
observations. Surface-orbit fine-tuning is rejected as the paper mechanism.
No strength, learning-rate, checkpoint, or soup-weight sweep is authorized.
The locked d8k4/d9k4 and unused DRENDS sequences remain closed.
