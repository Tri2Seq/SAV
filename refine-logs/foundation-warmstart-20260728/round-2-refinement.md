# Round 2 Execution Amendments

This document amends and completes `round-1-refinement.md`; all other artifact,
branch, iteration, metric, gate, and authorization terms remain immutable.

## Initializer Tensor

FoundationStereo and released-convention SAV disparities are each strictly
`[T,1,256,320]`. Both warm-start branches construct:

```python
flow_init_full = torch.cat(
    [d_init, torch.zeros_like(d_init)],
    dim=1,
)
```

The output must equal `[T,2,256,320]`. Channel zero must be bitwise equal to
the detached nonnegative initializer and channel one bitwise zero. Stacking,
broadcasting, squeezing away T, or adding a batch dimension is prohibited.
The unchanged SAV call itself receives this tensor for a `B=1,T=5` window.

## Canonical GT and Failure Mask

Native SCARED disparity is decoded as `raw_uint16 / 128`. Let
`native_valid = disparity > 0`. Canonical disparity is:

```python
support = bilinear(native_valid.float(), (256, 320), align_corners=False)
d256 = (
    bilinear(disparity * native_valid, (256, 320), align_corners=False)
    / support.clamp_min(1e-6)
)
d256 *= 320 / native_width
d256[support <= 0.999] = 0
```

The only common mask is then `gt_valid = d256 > 0`. If any branch has a NaN or
Inf at any `gt_valid` pixel, the complete screen fails before metrics. Once
finiteness passes, every spatial metric uses exactly `gt_valid`; no
prediction-dependent validity is allowed. TCE uses only the intersection of
the two adjacent frames' `gt_valid` masks within each T=5 window.

## Explicit Precision

On A100, FoundationStereo keeps float32 weights and RGB float32 `[0,255]`
input while its official forward is enclosed by CUDA autocast with
`dtype=torch.float16`. Its output is cast to float32 before `cat`. SAV,
initializer resize, scoring, and aggregation are float32 with autocast
disabled.

These exact formulas, along with their unit tests and source hashes, are
written to the pre-metric manifest. No result-dependent correction is allowed.

