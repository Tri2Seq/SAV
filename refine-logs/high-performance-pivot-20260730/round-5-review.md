# Round 5 Final Review

## Verdict

**RETHINK as a PhD-level central contribution. Continue as a controlled
empirical investigation. Overall score: 6.4/10.**

| Dimension | Score |
|---|---:|
| Problem Fidelity | 9/10 |
| Method Specificity | 7/10 |
| Contribution Quality | 3/10 |
| Frontier Leverage | 7/10 |
| Feasibility | 9/10 |
| Validation Focus | 9/10 |
| Venue Readiness | 3/10 |

## Strongest Supported Conclusion

On SCARED dataset8/9 development clips, promoted SAV's same-time 3x3 coarse
candidate field contains substantial reconstruction headroom. Oracle convex
reweighting changes macro EPE from `1.507658` to `0.993594`, with all-three
potential on all eight clips. The promoted mask does not recover this
headroom, and hard restriction of its 27-way distribution to the current
nine candidates worsens EPE to `1.519845`.

This proves candidate availability and failed hard truncation. It does not
yet prove domain miscalibration, harmful temporal candidates, descriptor
identifiability, a novel mechanism, or held-out generalization.

## Irreplaceable Missing Evidence

On unseen clips or devices, one specific additional observable signal must
produce a material gain over equally trained native-27 and center-9 mask
recalibration, using matched candidates, supervision, compute, and frozen
core. Removing the signal must remove the gain, and the mechanism must pass a
fresh closest-work review.

Same-data oracle or development gains cannot substitute for this causal
separation.

## Decision Table

| Outcome | Interpretation |
|---|---|
| Native-27 retraining reaches the target | Ordinary domain recalibration; strong engineering baseline only |
| Center-9 reaches or beats native-27 | Temporal candidates unnecessary here; still conventional recalibration |
| Frozen half descriptors beat quarter evidence and mask baselines | Useful missing high-resolution input; selector experiment justified |
| Descriptor fails but mask retraining succeeds | Existing output-head target adaptation is the bottleneck |
| Both fail | Correct candidates are not identifiable from current representations; stop output-head work |

If a learned high-resolution selector materially beats both recalibrated
masks on locked clips/devices, the work could reach approximately
`7.8-8.3/10`, a solid method paper and credible thesis chapter. Reaching 9
requires a non-obvious mechanism, causal necessity, fresh novelty clearance,
and held-out evidence.

If the current experiments fail, pivot upstream to endoscopic correspondence
identifiability at the feature/cost level. Do not add another selector, gate,
teacher, uncertainty branch, or fusion head.

