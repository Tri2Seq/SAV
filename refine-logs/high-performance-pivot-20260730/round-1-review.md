# Round 1 Review

## Verdict

**RETHINK**, overall score **4.3/10**.

## Scores

| Dimension | Score |
|---|---:|
| Problem Fidelity | 5/10 |
| Method Specificity | 4/10 |
| Contribution Quality | 3/10 |
| Frontier Leverage | 5/10 |
| Feasibility | 6/10 |
| Validation Focus | 5/10 |
| Venue Readiness | 3/10 |

## Critical Review

1. The proposed direct convex combination of disparities at the same
   coordinates in adjacent frames is not geometrically valid under camera
   motion, tissue deformation, depth change, and occlusion. Appearance
   warping alone does not transform disparity into the target camera frame.
2. A continuous `(t,x,y)` mask is too close to applying Any-Stereo's spatial
   implicit decoder to SAV's existing 3x3x3 convex upsampler. Integer-time
   queries do not substantiate a continuous-time representation, while
   fractional time is neither required nor supervised.
3. The 2% pilot gate contradicts the anchored target. From the promoted
   1.507658 EPE, a 10% reduction requires approximately 1.356892 EPE.
4. Convex reweighting cannot correct a biased coarse estimate when the
   correct disparity lies outside its local 3x3 neighborhood.
5. The proposal did not first establish that the final upsampler contains
   enough recoverable error to account for a large d8/d9 gain.

## Required Corrections

- Measure a same-time 3x3 convex oracle and a bounded local residual oracle
  before implementing a learned head. Report macro and per-clip headroom,
  including Bad1 and Bad2.
- Delete explicit time queries, raw cross-time disparity mixing, and
  time-reversal loss.
- If oracle headroom passes, use a current-time residual formulation:

  `D(q) = U(d_t)(q) + delta_d(q)`.

  Predict the residual from SAV's temporal hidden state and high-resolution
  left/right stereo evidence sampled along a bounded epipolar interval.
- Initialize the residual to zero and retain a matched continued-training
  control. LAS2-H posterior may be used as a training-only local teacher,
  but not as a second inference model.
- Use one gate aligned with the anchor: at least 10% macro EPE reduction,
  improved Bad1 and Bad2, and all-three improvement on at least 6/8 clips.

## Drift Warning

The original proposal weakened the target from a large anchored improvement
to a 2% upsampling gain and used a physically questionable temporal
operation. It must not be retained merely because it is easy to implement.

