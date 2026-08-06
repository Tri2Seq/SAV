# Round 0: Stereo-Anchored Near-Field Refinement

## Working title

**Leveraging Near-Field Lighting for Binocular Depth Estimation from Endoscopy Videos**

Method name: **NF-SAV** (Near-Field Stereo Any Video).

## Immutable problem anchor

Estimate accurate, temporally stable metric depth from rectified stereo
endoscopic RGB video. Training is restricted to SCARED datasets1--5, model
selection to datasets6--7, and datasets8--9 remain sealed for final evaluation.
No recorded pose, robot telemetry, external depth, calibration file, or
test-time optimization is permitted at inference. The released PPMStereo/SAV
video model supplies the metric stereo anchor and natural-video prior.

The goal is a material improvement in EPE and Bad2 without sacrificing temporal
consistency or practical runtime. Near-field lighting must explain and repair a
failure of binocular matching; it may not be used as an unconstrained monocular
replacement for metric stereo.

## Evidence that fixes the design

1. Released PPMStereo is much stronger than prior image stereo on datasets6--7,
   but still fails in low-texture, saturated, and radiometrically inconsistent
   tissue regions.
2. A direct SCARED implementation of the inverse-square brightness-gradient
   cue has essentially zero local correlation with depth gradient
   (`|r| < 0.014`). Raw intensity is therefore not an identifiable depth sensor
   under unknown albedo, normals, response, and specularity.
3. Direct PPS losses during source training improve datasets6--7 EPE by only
   0.03%. Unconditional injection of the released PPSNet teacher improves
   datasets6--7 by 0.83% but regresses sealed datasets8--9. Both routes are
   rejected.
4. The remaining falsifiable hypothesis is conditional complementarity: a
   mature near-field representation may propose locally useful surface
   corrections, but binocular evidence must determine when those corrections
   are geometrically admissible.

## Physical-statistical formulation

For view `v` and surface point `X`, the useful idealization is

`I_v(X) = g_v(rho(X) * max(n(X)^T l_v(X), 0) / ||X-L_v||^2) + s_v(X)`.

Unknown reflectance `rho`, normal `n`, camera response `g_v`, and specular term
`s_v` make depth non-identifiable from one intensity. Across a calibrated
rectified stereo pair, however, a disparity hypothesis determines whether two
pixels can represent the same `X`. Near-field appearance is therefore used as
a conditional likelihood over a stereo hypothesis, not as standalone metric
depth.

Let `d_s` be the PPMStereo disparity and let a frozen PPSNet encoder/refiner
produce a relative surface proposal `d_p`. A robust per-frame affine alignment
maps it into the scale of `d_s`, without ground truth. The only allowed
candidate correction is

`Delta_p = clip(A(d_p; d_s) - d_s, -2, 2)` pixels.

NF-SAV predicts one local acceptance probability

`q = sigmoid(f_theta(E_stereo, E_nf, E_photo, E_sat, E_temp))`

and returns

`d = d_s + q * Delta_p`.

`E_stereo` is native stereo evidence or left-right reprojection residual;
`E_nf` is the frozen PPSNet near-field feature/proposal consistency;
`E_photo` is a robust local cross-view residual; `E_sat` masks saturation and
specularity; and `E_temp` is the existing SAV recurrent state or temporal
innovation. The zero-initialized head begins exactly at `d_s`. It cannot invent
metric scale, make a correction outside the bounded proposal, or form a second
mixture-of-experts route.

## Minimal staged implementation

### Gate 0: complementarity audit

On datasets1--5 and datasets6--7, with identical valid pixels, report:

- PPMStereo anchor and aligned PPSNet candidate metrics;
- fixed residual fusion;
- the per-pixel oracle between anchor and bounded candidate;
- candidate-win rate, oracle gain, and gain stratified by texture, saturation,
  photometric residual, disparity magnitude, and time.

Stop if the oracle cannot improve EPE by at least 10% and Bad2 by at least 10%
on datasets6--7. A weak oracle means the pretrained near-field module does not
contain enough complementary geometry.

### Gate 1: lightweight trust field

Freeze both pretrained networks and train only a small shared convolutional
trust head on datasets1--5. Compare the full head with parameter-matched
controls omitting near-field evidence, omitting binocular evidence, and using
shuffled near-field proposals. Promote only if it captures at least 20% of the
oracle EPE reduction and improves both EPE and Bad2 on datasets6 and 7.

### Gate 2: native SAV integration

If Gate 1 passes, move the same acceptance logit into each PPMStereo recurrent
update: the near-field branch proposes a bounded residual and native AAPC
correlation plus recurrent context accepts or rejects it. This avoids a large
post-processing network, preserves SAV temporal inference, and permits joint
LoRA adaptation of only the PPSNet/SAV interfaces. The post-hoc Gate 1 model is
then a mechanism diagnostic, not the final architecture.

## Primary claim and required controls

The intended claim is:

> Near-field monocular pretraining becomes useful for metric endoscopic stereo
> only when expressed as a bounded surface hypothesis whose acceptance is
> conditioned on binocular video evidence.

The claim requires matched controls: RGB+anchor without PPSNet, PPSNet without
binocular evidence, unconditional fusion, shuffled PPS features/proposals, a
parameter-matched residual head, and ordinary PPMStereo continuation training.
The shuffled control must remove most of the incremental gain.

## Success criteria

On datasets6--7, seed-0 pilot first:

- at least 5% relative EPE improvement over the best pure-RGB anchor, with 10%
  as the target;
- Bad2 improves in the same direction on both dataset aggregates;
- DTCE does not regress by more than 0.5%;
- improvement is strongest in predeclared low-texture/high-residual or large-
  disparity strata;
- inference remains stereo RGB only and the added trainable module is small
  enough for real-time optimization after the accuracy gate.

Datasets8--9 are evaluated only once after architecture, checkpoint, and all
thresholds are frozen.

## Stop rule

Do not rescue a failed Gate 0 or Gate 1 by adding more experts, an external pose
branch, broad hyperparameter sweeps, or an unconstrained decoder. If the mature
near-field proposal has no validation complementarity, return to native stereo
candidate re-decision rather than decorating the model with lighting theory.
