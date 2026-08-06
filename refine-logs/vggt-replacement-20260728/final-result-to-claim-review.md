# Final Result-to-Claim Review

`claim_supported: no`

`confidence: high`

`route: close exact branch; no recomputation; no training`

Full VGGT fails all four preregistered gates in the wrong direction. Relative
to corrected VDA, macro top-1 changes by -16.5471 percentage points and
six-negative pairwise accuracy changes by -14.6550 points. Relative to
singleton VGGT, the same deltas are -0.5195 and -0.6731 points. Both primary
metrics are worse than VDA on all three sequences and all 12 five-frame
windows. Full pairwise accuracy is only 51.9165%, while top-1 is 5.1407%,
below seven-candidate uniform chance.

The prelaunch establishes that the official-PIL, current-DPT-tap, frozen-SAV
attachment, separate-view path is reproducible, stateless, finite, and fits an
A100. Recalculation verified the window means, sequence macro, pixel counts,
deltas, and gates. The tensor-preprocessing discrepancy is diagnostic only and
does not affect the official-PIL scored path. No scorer or manifest bug
licenses recomputation.

The evidence therefore closes the fixed-checkpoint, official-preprocess,
current-tap, separate-view, no-projector direct VGGT transplant. It does not
claim that every VGGT representation or joint-view method is ineffective.
Projector, tap, preprocessing, or resolution rescue and SAV training are
prohibited for this branch.

