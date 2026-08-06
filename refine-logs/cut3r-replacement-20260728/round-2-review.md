# CUT3R Round 2 Hostile Review

## Verdict

- Protocol and implementation rigor: **9.0/10**
- Research-refine doctoral-weighted score: **7.2/10**
- Protocol verdict: **READY**
- Doctoral contribution status: engineering screen only
- Authorization: implement now; launch the four 200-step branches only after
  every prelaunch assertion passes. No Round 3 is required.

## Required Implementation Sentinels

1. Freeze the inverse grid exactly:

   `gx = 2*(xc+0.5)/Wc-1`, `gy = 2*(yc+0.5)/Hc-1`.

2. Freeze the VDA forward grid exactly:

   `xo=(xc+x0+0.5)*W/Wr-0.5`,
   `yo=(yc+y0+0.5)*H/Hr-0.5`.

   Forward and inverse sampling both use bilinear interpolation with
   `align_corners=False`.
3. Verify both grids with analytic x/y coordinate ramps inside the common
   valid ROI.
4. Define the attachment-valid feature mask as
   `avg_pool2d(mask,4,stride=4)==1`, then map it by nearest neighbor to the
   final prediction/native-GT coordinates and intersect it with GT validity.
5. The bit-identical preprocessing reference and wrapper must begin from the
   same reconstructed uint8 buffer and call the same Pillow, torchvision
   tensor conversion, and `.5/.5` normalization. Record Pillow and
   torchvision versions.
6. Verify widened function equivalence in CPU FP64 and use dtype-aware
   `assert_close` on the actual device. Initial parameter SHA256 values must
   match, while parameter objects, storage, and optimizer states remain
   independent.
7. Pass a fresh initial state tuple directly into every reset-history decoder
   step. Never run a historical step and reset afterward.
8. Run the hook/output, official-forward equivalence, reset intervention,
   view isolation, optimizer exclusion, and checkpoint exclusion assertions.
9. Freeze hashes of code, environment, commands, split, and checkpoints
   before launch.

The step-200 VDA `+/-0.5%` sentinel is a post-run invalidation rule. If it
fails, all four branches are invalid; no favorable CUT3R result may be kept.

## Claim Boundary

The controls are sufficient for a mature-module transplant screen and for a
joint carried-state-plus-pose-memory intervention. They do not make CUT3R
versus VDA an intrinsic representation comparison, and they do not establish
a doctoral contribution.
