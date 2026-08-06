# Round 2 Review

## Verdict

**REVISE**, overall score **5.6/10**.

| Dimension | Score |
|---|---:|
| Problem Fidelity | 8/10 |
| Method Specificity | 6/10 |
| Contribution Quality | 4/10 |
| Frontier Leverage | 6/10 |
| Feasibility | 5/10 |
| Validation Focus | 6/10 |
| Venue Readiness | 4/10 |

## Critical Findings

### The bounded residual oracle overstates learnability

The oracle uses the exact sign and magnitude of the ground-truth error at
every pixel. It only proves that the answer is inside an interval, not that
image evidence can select the correction under repeated texture, occlusion,
specularity, subpixel sampling, or invalid right-image coordinates.

The decisive diagnostic must lock `K`, `Delta`, descriptor level, boundary
masks, and disparity convention. It must measure both the nearest candidate
oracle and whether frozen descriptor similarity ranks an improving candidate.
The oracle ceiling should exceed 20% if the learned model is expected to
deliver 10%.

### Promoted SAV has no full-resolution stereo descriptors

SAV's shared image encoder and VDA branch expose quarter-resolution features.
Half-resolution activations exist transiently inside `BasicEncoder.layer1`,
but are not exposed or trained explicitly as stereo descriptors. Naive
full-resolution candidate materialization would also be prohibitively large.

The smallest credible interface is:

```text
D_sav       : [BT, 1, H,   W]       full-pixel disparity
F_L2, F_R2  : [BT, 64, H/2, W/2]    BasicEncoder layer1
Z_L2, Z_R2  : [BT, 16, H/2, W/2]    normalized shared projection
H4          : [BT, 128, H/4, W/4]   final recurrent hidden state
H2          : [BT, 16, H/2, W/2]    projected hidden state
E           : [BT, 9, H/2, W/2]     candidate stereo evidence
B           : [BT, 9, H/2, W/2]     temporal prior logits
R2          : [BT, 1, H/2, W/2]     full-pixel residual
```

For `K=4`, `Delta=1` pixel, right features are sampled at
`x_2-(d0+k)/2`. Candidate computation must be chunked and retain only scalar
evidence.

### The mechanism is still conventional

Local epipolar candidates with softmax regression resemble RAFT-style
correlation, cost-volume posterior regression, and a generic extra
fine-resolution stereo update. The most defensible focused mechanism is an
explicit factorization of current-frame stereo likelihood and SAV temporal
hidden-state prior:

`logit_k = E_k/tau + B_k(H2,Z_L2)`.

An output scalar `alpha`, initialized to zero, is required to reproduce SAV
exactly at initialization. The method must beat a parameter-matched extra
half-resolution correlation/recurrent refinement stage.

## Kill Criteria

1. Stop if the exact `K=4`, `Delta=1` candidate oracle has less than 20%
   macro EPE headroom or lacks all-three potential on at least 6/8 clips.
2. Stop if frozen half-resolution descriptor similarity chooses an improving
   candidate on at most 55% of correctable pixels, or fails on more than two
   clips.
3. Stop if frozen-core LOCO gives less than 7% EPE improvement, regresses a
   Bad metric, or wins all three on fewer than 5/8 clips.
4. Stop if the final method misses 10% EPE, either Bad metric, or 6/8
   all-three wins.
5. Stop the novelty claim if a parameter-matched generic half-resolution
   refinement is within 1% relative EPE.
6. Same-data success without locked external/device improvement is benchmark
   specialization, not the intended general contribution.

