# Novelty Check: Cross-Resolution Evidence Innovation

## Overall Assessment

- **Score:** 2.5/10
- **Recommendation:** ABANDON as the central claim; retain only as a cheap
  diagnostic.

## Decisive Algebraic Problem

Let centered half- and quarter-resolution scores be `Delta_h` and `Delta_q`,
and define `I=Delta_h-stopgrad(Delta_q)`. If the correction adds `I` back to
the quarter score, its forward value is exactly

```text
Delta_q + I = Delta_h.
```

With a coefficient it becomes ordinary linear multiscale fusion. `stopgrad`
changes optimization but not the inference-time value and therefore does not
prevent evidence double counting.

Used alone, the difference is also not a correctness score: a candidate
rejected at both scales can receive a positive difference merely because the
quarter scale rejects it more strongly.

## Closest Work

- Any-Stereo: cross-scale high-resolution context for recovering detail.
- Consistency-aware Self-Training (CVPR 2025): multi-resolution disagreement
  to locate stereo errors.
- CAR-Stereo and URS-Stereo: high-resolution local residual search around a
  coarse disparity.
- Wavelet-Stereo: explicit high-/low-frequency stereo refinement.
- RRESM: high-frequency disparity refinement on SCARED boundaries.
- Double Cost-Volume Stereo and ELFNet: multiscale cost/evidential fusion.

## Allowed Use

Half-only, quarter-only, and half-minus-quarter frozen selectors remain
useful parameter-free diagnostics. If half-only improves the benchmark, it
supports ordinary high-resolution candidate reweighting. The score
difference may be called cross-scale evidence disagreement, but not
conditional new evidence or a mechanism that avoids double counting.

