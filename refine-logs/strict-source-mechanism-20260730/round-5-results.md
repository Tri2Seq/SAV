# Round 5 Results: Additive IGEV Geometry Is Insufficient

The pilot queried the frozen official IGEV `Combined_Geo_Encoding_Volume` at
SAV's current 1/4 disparity and injected it through a zero-initialized
`1x1, 162->128` projection before the SAV video update block.

The zero-init smoke exactly reproduced the ordinary first-step loss
(`10.8013916`). After 50 seed-0 steps on d1--d5:

| variant | d6k1 EPE | d6k1 Bad2 | d7k3 EPE | d7k3 Bad2 |
|---|---:|---:|---:|---:|
| ordinary SAV, LR 1e-5 | 0.59141 | 1.9261 | 7.63225 | 45.6398 |
| full core, projection LR 1e-3 | 0.59281 | 1.9528 | 7.59400 | 45.7247 |
| projection only, LR 1e-3 | 0.59504 | 2.0424 | 7.64961 | 45.1223 |

The best EPE improvement on d7k3 is only `0.50%` and regresses d6k1. The
projection-only branch improves d7k3 Bad2 but worsens EPE. Frozen IGEV
evidence therefore cannot overcome SAV's update dynamics through a simple
additive interface.

The next proposal reverses the ownership: retain Endo-IGEV as the spatial
stereo estimator and inject pretrained VDA temporal features into IGEV's
update state through a zero-initialized adapter.

Datasets 8 and 9 were not accessed.
