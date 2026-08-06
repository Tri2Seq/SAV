# Claims From Results

## Gate Verdict

- `claim_supported`: partial
- `confidence`: high
- Evaluated artifact: MacroStereo conference draft, 2026-08-05

The evidence supports the SCARED datasets8--9 full-system result and the
isolated ESC effect. It does not isolate CGM or BiDA8 individually and does not
establish cross-dataset or clinical generalization.

## Supported Claim

On SCARED datasets8--9 comprising eight clips and 160 frames,
MacroStereo-Accuracy uses only pre-rectified stereo RGB during inference and
achieves 1.4857 px EPE, 17.1957% Bad2, 1.3777 mm evaluator-converted depth MAE,
and 0.7546 mm DTCE. Relative to reproduced Stereo Any Video, these are
improvements of 8.01%, 17.49%, 10.26%, and 2.59%, with EPE improving on six
clips and DTCE on all eight. In a controlled frozen comparison, ESC further
reduces EPE by 3.76% without changing DTCE at reported precision.

## Evidence Boundary

- The complete PromptStereo -> SIFT-CGM -> frozen BiDA8 -> ESC chain is
  supported on SCARED datasets8--9.
- The controlled Accuracy-without-ESC versus Accuracy comparison supports the
  ESC contribution to EPE, Bad2, and depth MAE.
- The descriptive paired clip-bootstrap reduction of [0.028, 0.250] px is
  consistent with a positive aggregate effect, but eight clips do not justify
  broad population-level significance.
- Stream timing on d8k1 and d9k3 documents two deployment operating points; it
  does not establish all-clip real-time performance and does not time Accuracy.
- Pixel disparity is absolute in image coordinates; millimetre depth still
  requires downstream rig calibration through `f_x B`.

## Missing Evidence

1. Frozen PromptStereo and PromptStereo+CGM rows under the same final test
   protocol, completing component attribution before the existing +BiDA8 and
   +ESC rows.
2. An unchanged-pipeline evaluation on an independent endoscopic video dataset
   or camera rig.
3. Longer continuous sequences for fixed-anchor drift and disocclusion.
4. Stream timing on all eight clips, including deadline-miss rates.
5. Accuracy runtime before making any real-time claim for the accuracy system.

## Routing

Use the SCARED-specific full-system claim above in the paper. Treat CGM as a
derived component of the evaluated chain rather than assigning it an isolated
numerical gain. The next experimental priority is the two missing frozen
component rows; cross-dataset evaluation follows after component attribution.
