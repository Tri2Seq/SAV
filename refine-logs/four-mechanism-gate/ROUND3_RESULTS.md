# Range-Motion Refinement Gate — Round 3

All variants retain the selected range-weighted temporal-increment core and
change one structural refinement. Results are seed-0, step-500 held
development metrics.

| refinement | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| direct | 4.1843 | 47.9989 | 2.6983 | 0.04889 | 0.81508 |
| selected range-motion core | 4.1682 | 47.4509 | 2.6756 | 0.04856 | 0.81459 |
| inverse photometric risk | 4.2002 | 47.6483 | 2.7074 | 0.04915 | 0.81480 |
| log-range temporal | 4.1998 | 47.5399 | 2.6873 | 0.04881 | 0.81561 |
| motion-trimmed temporal | 4.1988 | 47.7614 | 2.6886 | 0.04878 | 0.81664 |
| **surface-shape coupling** | **4.1332** | **47.1629** | **2.6428** | **0.04793** | **0.81441** |

Surface-shape coupling improves all five aggregate metrics and increases the
EPE gain over direct to 1.22%. It improves d3k3 and d5k1 but worsens d4k3.
Inverse photometric risk has the complementary pattern: it improves d3k3 and
d4k3 but worsens d5k1. The next optimization gate combines these two terms and
requires all three clips to improve.
