# Confirmation Protocol Failure

The original confirmation protocol was opened once on all four frozen
step-200 branches. All branches stopped at the same data firewall before
writing result JSON:

```text
RuntimeError: d6k5 requires exactly 20 frames, got L1 R1 D1
```

An objective inventory found that d6k5 and d7k5 each contain one left image,
one right image, and one disparity target. They cannot satisfy either the
20-frame protocol or `T=5`. The other d6/d7 keyframes contain 584--2197
frames. The original ten-video confirmation is therefore invalid and
unexecutable.

Before failure, stdout revealed d6k1--k4 EPE:

| Branch | d6k1 | d6k2 | d6k3 | d6k4 |
|---|---:|---:|---:|---:|
| VDA | 0.90869143 | 1.04132223 | 1.23271699 | 1.25359138 |
| Ordered | 0.84908755 | 0.98288296 | 1.22785314 | 1.22361169 |
| No-history | 0.80400395 | 0.94320270 | 1.18964563 | 1.19781363 |
| Singleton | 0.93534877 | 1.03719948 | 1.25451429 | 1.28578172 |

No d7 metric was reached. The corrected evaluation is consequently labeled
protocol-corrected, branch-locked, and partially revealed. Rerunning d6 is an
audit and must reproduce these values to five decimal places before d7 is
opened.
