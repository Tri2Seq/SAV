# Round 1 Hostile Review

## Verdict

Conditionally valid as a composition gate (7/10), but not a contribution.

The required comparison is SAV native, IGEV standalone, IGEV->SAV, and
SAV->SAV. `flow_init` skips SAV's 1/16 and 1/8 stages, so the direct warm-start
result confounds external geometry with a changed execution path. A positive
claim requires EPE, Bad2, and temporal consistency, not EPE alone.

The two IGEV checkpoints are laboratory-trained models, not released models;
their data provenance must be stated accurately.

If IGEV standalone is better but SAV refinement makes it worse, the single
disparity warm-start route must close. Evidence-level fusion is justified only
after an independent cost-volume/posterior oracle demonstrates that useful
modes survive in IGEV evidence.

## Frozen Pass Criterion

On d7k3, IGEV->SAV must beat the best of SAV native, IGEV standalone, and
SAV->SAV by at least 5% EPE with lower Bad2. On d6k1, EPE regression must be
below 2%, Bad2 regression below one point, and DTCE below 1.05x SAV.
