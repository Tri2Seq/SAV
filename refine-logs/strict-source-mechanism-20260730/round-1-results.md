# Round 1 Results

## Direct Quarter-Resolution Warm Start

| Initialization | Clip | EPE | Bad1 | Bad2 |
|---|---|---:|---:|---:|
| EndoSLAM IGEV -> SAV | d6k1 | 0.5968 | 15.845 | 2.061 |
| EndoSLAM IGEV -> SAV | d7k3 | 6.2421 | 70.084 | 46.565 |
| FlexEndo IGEV -> SAV | d6k1 | 0.5953 | 15.786 | 2.015 |
| FlexEndo IGEV -> SAV | d7k3 | 6.5062 | 69.962 | 46.252 |

EndoSLAM initialization improves d7k3 EPE by about 9.6% relative to the
same-protocol SAV cache, with negligible d6k1 regression. It nevertheless
worsens Bad1/Bad2 and is worse than standalone IGEV EPE. SAV does not provide
beneficial refinement of the external solution.

## Full Coarse-to-Fine Warm Start

An isolated temporary implementation initialized SAV at 1/16 and retained its
complete 1/16->1/8->1/4 cascade.

| Initialization | Clip | EPE | Bad1 | Bad2 |
|---|---|---:|---:|---:|
| EndoSLAM IGEV -> full SAV | d6k1 | 0.5945 | 15.733 | 2.030 |
| EndoSLAM IGEV -> full SAV | d7k3 | 7.9639 | 69.090 | 45.044 |
| FlexEndo IGEV -> full SAV | d6k1 | 0.5946 | 15.743 | 2.036 |
| FlexEndo IGEV -> full SAV | d7k3 | 8.0724 | 69.151 | 45.153 |

The full cascade amplifies the difficult-sequence error. The temporary core
switch was removed after this stop gate.

## Decision

Reject single-disparity IGEV warm starts. Do not tune scale, blending, or a
learned output selector. The next permissible gate is an IGEV posterior
top-K/entropy diagnostic on d1--7. It must show useful correct-mode evidence
before any cost-level integration is implemented.
