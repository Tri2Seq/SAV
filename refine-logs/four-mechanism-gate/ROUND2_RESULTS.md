# Range-Motion Coupling Gate — Round 2

All variants use released SAV, seed 0, identical data order and 500 updates.
The direct and range-only rows are frozen Round-1 references.

| mechanism at step 500 | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| direct | 4.1843 | 47.9989 | 2.6983 | 0.04889 | 0.81508 |
| range only | 4.1722 | 47.5530 | 2.6807 | 0.04862 | 0.81508 |
| range + raw temporal | 4.1849 | 47.4882 | 2.6877 | 0.04881 | 0.81493 |
| motion-trimmed range + temporal | 4.1840 | 47.9440 | 2.6873 | 0.04867 | 0.81587 |
| range + log temporal | 4.1829 | 47.4221 | 2.6770 | 0.04864 | **0.81447** |
| **range-weighted raw temporal** | **4.1682** | **47.4509** | **2.6756** | **0.04856** | 0.81459 |

Range-weighted raw temporal increments improve all five metrics over direct and
all five over range-only. The EPE gain over direct is still only 0.39%, so this
is a positive mechanism gate, not a paper-level result. d4k3 remains worse than
direct (5.5828 versus 5.5534), motivating reliability-aware temporal coupling.
