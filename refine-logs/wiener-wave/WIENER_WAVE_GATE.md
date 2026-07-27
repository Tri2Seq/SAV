# Function-space ambiguity gate

Date: 2026-07-27

## Hypothesis

Adaptation corrections are treated as temporal waves rather than independent
weight coordinates. Two parameter-free estimators were tested:

1. a train-GT spectral contraction, fitting one constrained least-squares
   coefficient in `[0, 1]` per temporal frequency on all 24 official datasets
   1--7 training keyframes;
2. a five-seed empirical-Bayes posterior in prediction Fourier space, using
   either one uncertainty per frequency or one per frequency and pixel.

The first estimator asks which adaptation frequencies match the required
training correction. The second asks which correction waves are reproducible
across independent adaptation seeds.

## Train-GT contraction

Training EPE is 1.0153 px for released SAV and 0.6136 px for the adapted
model. The fitted contractions are

`[1.000, 0.952, 0.924, 0.855, 1.000, 1.000, 1.000, 0.928, 0.930, 1.000, 1.000]`.

The in-sample fit therefore retains nearly every band. On the disjoint
d3k3/d4k3/d5k1 development clips:

| method | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| direct seed-0 adaptation | **4.1843** | **47.999%** | **2.6983 mm** | **0.04889** | **0.8151 mm** |
| train-GT spectral contraction | 4.1878 | 48.093% | 2.7023 mm | 0.04896 | 0.8175 mm |

The estimator mistakes training-keyframe memory for transferable frequency
content.

## Cross-seed posterior

| method | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| five-model output mean | **3.7257** | **43.573%** | **2.4138 mm** | **0.04341** | **0.8030 mm** |
| global frequency posterior | 3.7642 | 43.966% | 2.4470 mm | 0.04405 | 0.8049 mm |
| local frequency posterior | 3.7863 | 43.804% | 2.4614 mm | 0.04434 | 0.8044 mm |

Global mean shrinkage is 0.954. Local mean shrinkage is 0.871, with 4.74% of
coefficients set to zero.

## Decision

**FAIL.** Neither training-GT alignment nor cross-seed agreement identifies
transferable correction waves well enough. No cutoff, prior strength, or
posterior-temperature sweep is authorized. The positive Gaussian-5 fallback
remains an empirical control, not evidence for a general ambiguity theory.
