# Round 3 Review

## Verdict

**REVISE**, overall score **6.0/10**.

| Dimension | Score |
|---|---:|
| Problem Fidelity | 8/10 |
| Method Specificity | 6/10 |
| Contribution Quality | 4/10 |
| Frontier Leverage | 7/10 |
| Feasibility | 7/10 |
| Validation Focus | 6/10 |
| Venue Readiness | 4/10 |

## Findings

- The proposal is ready for the oracle and descriptor diagnostics, but not
  yet for a controlled learned-method pilot.
- Calling normalized dot products a likelihood and SAV hidden state a
  temporal prior is unjustified. Both contain correlated current-frame
  evidence, so their sum is an additive energy model, not a Bayesian
  factorization.
- A free output scale can violate the candidate support measured by the
  oracle. The deployed correction must remain inside the exact tested
  support.
- The trainable recipe, invalid-candidate softmax mask, loss, temperature,
  and boundary behavior must be fixed.
- Descriptor rank alone is insufficient. Frozen evidence must produce an
  outcome-level EPE gain without Bad1/Bad2 regression on at least 6/8 clips.
- The conventional joint-fusion baseline must share inputs, evidence,
  projections, loss, optimization, receptive field, and compute. A doctoral
  mechanism needs a material advantage, approximately 3% relative EPE.

## Minimum Plausible Novel Delta

Use only cross-resolution evidence that was unavailable to SAV's original
quarter-resolution matcher:

```text
I_k =
    (E_half_k - E_half_0) / tau_half
  - stopgrad((E_quarter_k - E_quarter_0) / tau_quarter)

p_k = softmax_k(B_k(H_half) + I_k)
```

Candidate centering removes additive score offsets. Subtracting the stopped
quarter-resolution evidence tests the focused claim that correction should
be driven by epipolar information newly revealed at half resolution, rather
than double-counting coarse evidence already used by SAV.

This is only plausibly novelty-bearing and requires independent comparison
with residual cost-volume and coarse-to-fine refinement literature.

