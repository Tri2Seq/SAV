# Final Reviewer Decision

**Verdict: PROCEED, 9.63/10.**

| Review item | Weight | Score |
|---|---:|---:|
| Scope and independence discipline | 10% | 9.5 |
| Artifact, tap, and attachment freeze | 10% | 9.5 |
| Coordinate and deployment contract | 15% | 9.5 |
| Preprocessing and numerical contract | 10% | 9.5 |
| Strict cosine correctness | 15% | 10.0 |
| Metric and gate non-redundancy | 15% | 9.5 |
| Common-valid set and aggregation | 15% | 9.5 |
| Prelaunch, stopping, and authorization discipline | 10% | 10.0 |
| **Weighted total** | **100%** | **9.63** |

The round-2 manifest defines one fair and auditable frozen screen. Official PIL
is the only scored preprocessing path; the deployment feature, GT geometry,
candidate sign, common-valid mask, strict cosine, tie handling, pairwise metric,
numeric precision, pre-metric hashing, and advancement gates are all uniquely
specified.

**Authorization boundary:** implement and run the prelaunch audit. Only if all
nine audit items pass, run the corrected VDA/full-VGGT/singleton-VGGT frozen
screen. Do not integrate VGGT into SAV and do not run any training. A structural
audit failure stops the branch. Any screen result must return for review before
further action.

