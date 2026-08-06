# Round 1 Refinement: Endoscopic IGEV Initialization for SAV

## Single Question

Can a mature endoscopic IGEV stereo model supply a better geometric basin while
SAV's pretrained video updater supplies the final temporal and local
refinement?

This is a composition gate, not yet a novelty claim.

## Why This Gate

The strict d6/d7 diagnosis separates two failure regimes:

- left/right photometric mismatch and temporal change are consistently harder
  in all 8 clips;
- the aggregate large-disparity excess is dominated by the catastrophic d7k3
  sequence.

Two locally available IGEV checkpoints were trained independently on
EndoSLAM/FlexEndo data. On d7k3 they reach 5.84/5.72 EPE versus SAV's 6.91 in
the same cached comparison, while the per-pixel SAV/IGEV oracle reaches about
3.55. Their errors are complementary even though neither model alone is a
replacement for SAV.

## Minimal Mature-Module Composition

Use the released OpenStereo IGEV prediction as SAV's existing `flow_init`.
No new network, selector, loss, or output fusion is added. SAV then runs its
native quarter-resolution recurrent refinement from that geometry.

Four seed-0 pilots are sufficient:

- EndoSLAM IGEV -> SAV on d6k1 and d7k3;
- FlexEndo IGEV -> SAV on d6k1 and d7k3.

Datasets 8 and 9 are not read.

## Stop/Go Rule

Stop the direct warm start if it cannot improve d7k3 without a material d6k1
regression. If it passes, the next mechanism is to retain SAV's full
coarse-to-fine video path while injecting IGEV evidence at the coarse
initialization, rather than skipping the 1/16 and 1/8 stages as the current
`flow_init` path does.

The doctoral question is considered only after this composition works:
how should independently pretrained stereo evidence and video evidence be
combined under view-dependent endoscopic radiance? A negative pilot closes
that question for this pair of models.
