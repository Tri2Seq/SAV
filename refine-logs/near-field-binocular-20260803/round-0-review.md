# Round 0 Review: Leveraging Near-Field Lighting for Binocular Depth Estimation from Endoscopy Videos

## Score /10

**4.5/10**

## Verdict

**Major revision; the current proposal is not yet a doctoral-level method.**

The problem is important and the negative evidence is unusually useful, but the
proposed equation is still a bounded late-fusion gate between a strong stereo
estimate and a monocular teacher. Calling the scalar field a probability does
not make it a physical likelihood, and clipping the teacher residual does not
turn post-processing into binocular inference. The proposal can become a
credible contribution only if near-field information changes the disparity
hypothesis evidence *before* the final SAV commitment, and if the experiment
isolates PPS-specific lighting geometry from generic monocular semantics.

## Strongest contribution

The strongest idea is not the gate. It is the restrained scientific statement
that near-field appearance is non-identifiable as standalone metric depth but
may be useful as a conditional likelihood inside metric stereo. This is
consistent with the measured failure of the raw inverse-square cue
(`|r| < 0.014` in every texture quartile) and with the failure of both PPS loss
regularization and unconditional PPSNet fusion. The metric stereo anchor,
pure-RGB inference contract, sealed datasets8--9 protocol, and explicit stop
rules are all appropriate.

A publishable mechanism could follow from one sharper hypothesis:

> A PPS-trained surface representation supplies candidate-wise, cross-view
> shape agreement that increases the correct-disparity margin specifically
> where SAV's natural-image correlation is ambiguous under weak texture,
> saturation, or large disparity.

This hypothesis is falsifiable without training a gate and directly connects
lighting pretraining to binocular matching.

## Fatal weaknesses

1. **The present method is mathematically a two-expert output mixture.**
   `d = d_s + q(A(d_p;d_s)-d_s)` is equivalent to a spatially varying convex
   combination of the SAV output and an aligned PPSNet output, subject to a
   clip. The statement that it is not a mixture-of-experts route is therefore
   false in substance. A strict reviewer will identify it as confidence-gated
   post-processing.

2. **`q` is not tied to the stated image-formation model.** Nothing in the
   training objective requires it to approximate a likelihood ratio, cancel
   reflectance, respect left-right correspondence, or respond to distance-
   dependent illumination. A small CNN can simply learn SCARED-specific error
   correction from RGB, disparity magnitude, or anatomical appearance.

3. **PPSNet-specific near-field information is not isolated.** PPSNet also
   contains strong DINO/semantic features and a monocular shape prior. A gain
   over SAV would not establish that near-field lighting caused it. Shuffling
   PPS features is too weak a control; any useful pretrained feature fails when
   shuffled.

4. **The proposal repeats the weakest part of BridgeDepth at a later stage.**
   BridgeDepth-style monocular/stereo latent alignment at least couples the two
   representations during hypothesis reasoning. The present proposal aligns a
   finished monocular depth to a finished stereo depth and learns a selector.
   Its current difference from prior monocular-stereo fusion is application
   domain and clipping, not a new inference principle.

5. **The candidate construction is circular.** Robustly aligning `d_p` to
   `d_s` makes the alleged independent surface hypothesis inherit the anchor's
   scale and distribution. A correction can be complementary, but the design
   does not show which information remains independent after alignment.

6. **The fixed `+-2 px` bound conflicts with the target failure mode.** It
   cannot recover a large-disparity wrong basin or materially repair pixels
   whose error is already above Bad2. It is a safety device, not a mechanism
   for large-disparity re-decision.

7. **The empirical prior is adverse.** Direct PPS fusion improved datasets6--7
   by only 0.83% and regressed datasets8--9. A learned selector can fit around
   that failure on datasets1--7, but without a candidate-level causal signal it
   is more likely to learn dataset identity than transferable near-field
   geometry.

8. **Temporal evidence is named but not specified.** `E_temp` could mean the
   native SAV state, prediction difference, or another learned branch. A
   post-hoc framewise gate does not address temporal stability, and a temporal
   smoothness loss can merely suppress motion.

## Required changes

1. Replace output-space expert mixing with a **candidate-wise near-field stereo
   likelihood** inside SAV's recurrent disparity inference. Do not use the
   PPSNet depth output as the final alternative expert.

2. Define a measurable pre-training diagnostic before implementing a decoder:
   for each disparity candidate, measure whether a frozen PPS representation
   increases the correct-versus-best-wrong epipolar margin relative to SAV
   features. Report this by texture, saturation, disparity, and SAV uncertainty.

3. Extract PPS representations independently in the left and right images and
   compare them *along each disparity hypothesis*. This makes the signal
   binocular. A per-view robust normalization is acceptable, but fitting a
   complete PPS depth map to `d_s` and then mixing outputs is not.

4. Use one minimal integration point: add the near-field candidate score as a
   residual log-likelihood to the native PPMStereo/AAPC correlation lookup, then
   retain its original recurrent update and temporal state. This is simpler and
   more defensible than a separate refinement decoder.

5. Separate lighting geometry from generic pretraining with matched controls:
   PPSNet representation, its DINO/backbone feature before PPS adaptation, a
   parameter-matched learned RGB feature, and PPS features after cross-view or
   temporal shuffling. A tone/color perturbation control should test whether
   the effect depends on the radiometric cue claimed.

6. Predeclare an adaptive candidate radius tied only to observable SAV
   ambiguity. Use a narrow band in confident pixels and native top-K/wider
   candidates in ambiguous large-disparity pixels. The method must re-rank
   explicit hypotheses rather than regress an unconstrained residual.

7. Define temporal success on warped, non-occluded regions and report both
   accuracy and DTCE. Reuse SAV's recurrent state first; add no new temporal
   network until the spatial candidate-margin gate passes.

8. Treat seed 0 as a pilot only. A doctoral claim eventually requires repeated
   seeds or paired uncertainty, per-dataset results, runtime/memory, and a
   second endoscopic domain. None of that is needed before the mechanism pilot.

## Minimal revised mechanism

Call the mechanism **Near-Field Epipolar Evidence (NFEE)**.

For each stereo frame, freeze a PPSNet-derived surface encoder and compute
left/right surface representations `h_L` and `h_R`. For every disparity
hypothesis `delta` already queried by PPMStereo, form a robust cross-view
surface agreement score

`C_nf(x, delta) = -rho(N(h_L(x)) - N(h_R(x-delta)))`,

where `N` is fixed robust channel normalization and `rho` is Charbonnier or
Huber distance. If the PPS output exposes a scalar inverse-depth/surface field,
include its normalized gradient agreement as a second fixed term; do not
affinely align its finished depth to the SAV output.

Measure SAV's candidate ambiguity `u_s` from its native local correlation
posterior and mask saturated pixels using an analytic RGB mask `m_sat`. Add one
zero-initialized scalar or one tiny shared calibration head:

`C(x, delta) = C_sav(x, delta) + beta(u_s, m_sat) * C_nf(x, delta)`.

The original PPMStereo recurrent update consumes `C` and produces the final
metric disparity. Metric scale still comes only from stereo, PPS does not
provide an output expert, and the existing SAV memory supplies temporal
consistency. The critical physical claim is now testable at the score level:
near-field pretraining should increase the correct-disparity margin under the
predeclared endoscopic failure conditions.

If a PPS surface proposal supplies a useful disparity far outside the native
local window, use it only to nominate an additional hypothesis whose score is
evaluated by the same SAV+NFEE evidence. Do not average its output with SAV.
This provides large-disparity re-decision without creating a second model
route.

The difference from PPSNet is metric binocular inference rather than monocular
relative depth. The difference from SAV/PPMStereo is the PPS-trained
candidate-wise surface likelihood under endoscopic lighting. The difference
from BridgeDepth-style latent fusion is that NFEE does not align generic mono
and stereo tensors or decode a mixed representation; it defines and tests an
epipolar likelihood for each disparity hypothesis and leaves metric estimation
to the stereo recurrent posterior.

## Decisive experiments

### Gate 0: representation margin, no training

On datasets1--5 and separately datasets6--7, query the same disparity
hypotheses and measure

`M = C(x,d_gt) - max_{|delta-d_gt|>2} C(x,delta)`.

NFEE must improve the correct-disparity margin over SAV alone in the
predeclared low-texture/high-residual and large-disparity strata, and must beat
the frozen DINO/backbone control. Require consistent direction on datasets6
and 7 separately. If this fails, the near-field premise is rejected before any
head is trained.

The old per-pixel output oracle may be reported as engineering headroom, but it
does not establish the mechanism. A 10% oracle gain alone is not persuasive,
because a pixel oracle uses unavailable ground truth and almost any
partially-independent predictor creates oracle gain.

### Gate 1: native recurrent integration

Freeze PPSNet and train only the scalar/tiny calibration of `C_nf` on
datasets1--5. Compare:

- SAV continuation training;
- SAV plus DINO/backbone epipolar evidence;
- SAV plus PPS-NFEE;
- PPS-NFEE with shuffled right-view features;
- PPS-NFEE with the candidate dimension shuffled;
- the original bounded post-hoc gate as a diagnostic control.

Promotion requires at least 5% EPE reduction and clear Bad2 reduction on
datasets6--7, improvement on both datasets separately, DTCE non-inferiority,
and a substantial loss of gain under both PPS-specific shuffles. Capturing
only 20% of a 10% oracle reduction is not enough: it permits a 2% gain while
claiming success. Require the actual 5% endpoint and at least 50% of the
observable NFEE oracle gain.

### Gate 2: causal and generalization tests

Freeze architecture and checkpoint before datasets8--9. Report per-clip and
aggregate EPE, Bad2, metric depth error, DTCE, latency, and memory. The key
causal plot is gain versus the predeclared SAV ambiguity/texture/saturation/
disparity strata, with identical bins for PPS, DINO, and shuffled controls.
Add a radiometric intervention such as monotone response change or localized
saturation at validation time: a genuine robust near-field likelihood should
deactivate or degrade predictably, while a semantic tissue selector will not
show the same candidate-margin behavior.

Only after these gates pass is the title's causal wording defensible. If Gate 0
fails, retire the near-field title rather than adding a larger gate or more
experts.
