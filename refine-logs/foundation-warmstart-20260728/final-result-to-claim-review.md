# FoundationStereo-to-SAV Frozen Pilot Audit

Date: 2026-07-28

## Verdict

`STOP / CLOSE`

```text
claim_supported: no
route: close_exact_branch
confidence: high
```

The implementation, scoring protocol, and aggregation are credible. No bug
was found that could reverse the failed result. Only three of five
preregistered gates pass, so the fixed FoundationStereo-small, 32-update,
256-by-320, positive `[d,0]`, SAV-12-fine direct composition is closed.

## Independent gate audit

| Gate | Result | Independent check |
|---|---:|---|
| F2S macro EPE at least 5% below native | FAIL | `0.871061` vs `0.828512`; F2S is 5.14% worse |
| Lower bad-2 and TCE within 1% of native | FAIL | `13.9991%` vs `13.2046%`; `0.196640` vs `0.147146` |
| Beats native and self on at least two sequences | PASS | d1 and d2; d2 gain is only `0.000114` EPE |
| Macro EPE at least 3% below self | PASS | `0.871061` vs `0.937083`, 7.05% lower |
| Macro EPE below standalone Foundation | PASS | `0.871061` vs `1.222944`, 28.77% lower |

The gates are a preregistered conjunction. Passing three of five is not an
overall partial pass.

## Paired results

- d1: F2S is `0.003154` EPE below native and `0.003859` below self.
- d2: F2S is `0.000114` below native and `0.000969` below self. This is a
  directional tie, not material superiority.
- d5: F2S is `0.130916` worse than native, although `0.193239` better than
  self. The macro spatial and temporal failures are concentrated here.

## Bug audit

No result-invalidating bug was found:

- Positive disparity is encoded as `[d,0]`; SAV applies its native quarter
  scale and `coords-flow` convention.
- Initializer inference skips the coarse stages and executes the frozen 12
  fine updates, while native executes 6+6+12.
- GT uses masked bilinear interpolation, support normalization,
  `320/native_width` scaling, and the sole `GT>0` valid mask.
- Nonfinite predictions on valid pixels fail rather than being masked.
- TCE uses only the four adjacent transitions inside each T=5 window.
- All 60 frame-branch checks have matching valid-pixel counts.
- Independent frame-to-window, transition-to-window, window-to-sequence, and
  sequence-to-macro recomputation has maximum discrepancy zero.
- Paired decisions, gates, manifests, checkpoint hashes, source hashes,
  strict loads, determinism, shapes, and memory checks are consistent.

Two low-severity hardening gaps cannot reverse this result:

1. Score and aggregate modes do not actively reject mismatched parent
   manifests, although the produced artifacts were independently verified.
2. The nonnegative Foundation disparity assertion is performed on the
   prelaunch d1 window rather than repeated for every scored window.

## Supported scope

The exact composition is not better than native SAV and does not preserve its
temporal quality. Within this frozen screen only, the Foundation initializer
is more useful than an extra self warm-start, and SAV refinement can reduce
standalone Foundation error. Neither observation authorizes training.

No rerun, iteration or resolution scan, scale calibration, smoothing,
blending, confidence gate, or training is permitted for this exact branch.
