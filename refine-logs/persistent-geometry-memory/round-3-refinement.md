# Round 3 Refinement: Reversible Geometry Commitment

## Evidence-driven pivot

The corrected correlation-only support gate fails decisively on datasets6/7:

- matched same-run PPMStereo: 1.85444 EPE, 20.9633% Bad2;
- correlation-only K=4 oracle: 3.56547 EPE, 42.6825% Bad2;
- wrong-top1/correct-alternative: 2.45%, below the fixed 10% gate.

Therefore a sparse posterior cannot replace PPMStereo's coarse initialization.
CSEA is closed before training. This is not the paper contribution.

A post-decoder diagnostic reveals a narrower positive fact. Retaining the
completed PPMStereo MAP as an anchor and adding three framewise epipolar
counterfactuals yields an unattainable oracle of 1.34376 EPE versus 1.79680 for
the cached matched MAP (-25.2%); K=8 reaches 1.21479. The final-MAP atom is no
longer described as a pre-decoder state. It motivates an explicitly
post-decoder method whose purpose is to reopen a rare erroneous commitment.

## New thesis

**Strong video stereo should commit by default, but commitment must be
reversible when endoscopic evidence remains ambiguous.** Natural-image video
pretraining supplies a highly accurate anchor. Specularity and low texture
occasionally make that anchor select a wrong basin. Independent raw modes are
too weak to replace it, yet contain useful counterfactuals exactly where the
anchor fails. The adequate state is therefore asymmetric: one trusted anchor
plus a small set of explicit alternatives, resolved jointly over time.

Provisional method name: **Reversible Geometry Commitment (RGC)**.

## Exact method boundary

RGC is a post-decoder structured inference layer, not an initializer and not
output averaging. The frozen PPMStereo backbone runs once and returns its MAP
video plus reusable stereo and left-video features. RGC then constructs at
each pixel a four-state lattice:

`H_t(x) = {d_map, d_cf1, d_cf2, d_cf3}`.

The anchor is the PPMStereo output. Counterfactuals are distinct NMS modes from
current-pair epipolar energy, separated from the anchor and one another. RGC
never consumes another model's prediction, calibration, pose, flow, or
metadata.

Each lattice node receives three explicit potentials:

1. **Anchor prior:** a learned or fixed bias favoring `d_map`, so ordinary
   accurate pixels remain unchanged.
2. **Stereo observation:** normalized current-pair energy at the candidate
   disparity.
3. **Temporal transition:** compatibility with candidate states transported
   from adjacent frames using only internal left-video feature correspondence.

Bidirectional sum-product or min-sum messages are passed over the fixed video
window:

`a_t(k) = o_t(k) + LSE_j[a_{t-1}(j) + psi_t(j,k)]`,

with an analogous backward message. The selected posterior MAP may keep the
backbone commitment or switch to a counterfactual. No unrestricted temporal
feature is stored by RGC; every message is indexed by an explicit disparity
candidate. A shared local refinement head is allowed only after the structured
selector itself produces a positive result.

## Why this is not fusion or smoothing

- Only one model produces a depth prediction; the other states are internal
  epipolar counterfactuals, not expert outputs.
- The operation is discrete structured inference over mutually exclusive
  geometric hypotheses, not a convex blend of disparity maps.
- Temporal evidence can cause a documented state transition from a wrong
  backbone mode to a previously non-winning alternative.
- K=1, no-message, shuffled-transition, and output-smoothing controls share the
  same backbone and candidate generator.

The distinguishing causal event is **commitment reversal**: PPMStereo is wrong
by more than 2px, a counterfactual is within 2px, messages select that
counterfactual without GT, and matched controls remain on the anchor.

## Minimal experiment

1. Correct and freeze the post-hoc candidate cache with same-run PPMStereo
   provenance. Datasets8--9 remain rejected in code.
2. Use a single internal seed-0 split within datasets1--7. Train only the node
   and transition potentials; freeze PPMStereo and the candidate generator.
3. Compare anchor-only, independent per-frame selection, K=1 temporal state,
   shuffled transitions, and full K=4 bidirectional inference.
4. Promote only if full RGC improves EPE and Bad2 over PPMStereo and every
   control, does not regress DTCE, and realizes a nontrivial fraction of the
   measured oracle headroom through verified commitment reversals.
5. If positive, unfreeze only the PPMStereo correlation/update tail at low
   learning rate. Use all allowed datasets1--7 for the frozen final fit and
   evaluate valid d8/d9 videos once.

## Round 3 implementation corrections

The Gate 0 artifact now binds promotion to the frozen causal K=4 manifest,
reports threshold and eligibility separately, averages mechanism statistics
per frame, synchronizes CUDA timing, separates baseline/proposal memory peaks,
corrects the fitted-energy sign, rejects invalid CLI values, and includes
synthetic peak tests. These corrections protect the evidence trail even though
the pre-decoder route has failed scientifically.
