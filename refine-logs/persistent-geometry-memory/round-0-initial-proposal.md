# Research Proposal: EndoPGEV — Persistent Geometry Evidence for Stereo Endoscopic Video

## Problem Anchor

- **Bottom-line problem:** Given only a rectified left/right RGB video, predict an accurate and temporally stable dense disparity video for endoscopy. The deployed model must not consume calibration, pose, optical flow, metadata, or an external monocular depth map.
- **Must-solve bottleneck:** In low-texture, specular, near-field endoscopy, the correct disparity often remains among several plausible stereo hypotheses, but current recurrent video stereo models collapse the evidence to one disparity trajectory too early. Once a transient false match wins, later temporal aggregation propagates the wrong basin instead of recovering the suppressed correct mode.
- **Non-goals:** A post-hoc ensemble, clip router, diagnostic-only study, calibration-dependent reprojection system, or a method whose claim reduces to ordinary fine-tuning.
- **Constraints:** SCARED datasets1--7 may be used for training and internal model development. Datasets8--9 are the only final test and must not be used for training or further selection. Seed 0 pilots precede stability runs. Pretrained SAV, IGEV, PPMStereo, and foundation features may be reused. Final inference input is stereo RGB video only.
- **Success condition:** Before final testing, a fixed method must beat the strongest matched SAV and PPMStereo baselines under dataset-held-out development across spatial and temporal metrics, with a mechanism ablation showing that persistent multi-hypothesis evidence—not extra parameters, output smoothing, or a second model at inference—is responsible. After freezing, the same method is evaluated once on datasets8--9.

## Technical Gap

IGEV preserves a rich geometry volume within one stereo pair, but its classifier collapses that volume to one initialization before temporal evidence exists. SAV and PPMStereo model time, but their recurrent states are generic feature/cost memories centered on an already selected disparity trajectory. Under ordinary natural imagery this is often sufficient. In endoscopy, a highlight can create a sharp but false correlation peak, while weakly textured tissue leaves several geometrically plausible peaks. Propagating the selected disparity or generic features cannot recover a correct mode after it has been discarded.

The failure is operationally supported rather than invented for the paper. On the difficult SCARED development sequence, the IGEV MAP estimate has 5.84 px EPE while its top-8 hypothesis oracle has 3.95 px EPE; adding SAV hypotheses lowers the unattainable oracle further. Conversely, static confidence rules, hand-designed posterior decoders, output-level temporal stabilizers, normalized correlation, and an additive frozen IGEV projection do not realize this headroom. The next adequate intervention must retain and learn over the ambiguity itself.

## Method Thesis

- **One-sentence thesis:** A stereo video model can resist transient endoscopic matching corruption by transporting and recurrently updating a compact multimodal geometry-evidence state before committing to a disparity.
- **Why this is the smallest adequate intervention:** It changes the recurrent state from one disparity basin to a small set of hypotheses and evidence scores; the encoders, foundation prior, correlation machinery, and final recurrent decoder are reused.
- **Why this route is timely:** It combines foundation-video representations with structured probabilistic state, using pretrained priors as the alignment substrate rather than as another output branch.

## Contribution Focus

- **Dominant contribution:** Persistent Geometry Evidence Memory (PGEM), a learned recurrent state in joint image-disparity space that retains, aligns, merges, and prunes multiple disparity hypotheses across a stereo video.
- **Supporting contribution:** Geometry Evidence Masking (GEM), a training-only masked-evidence objective that forces PGEM to recover a suppressed correct mode from temporal evidence instead of ignoring memory.
- **Explicit non-contributions:** Model ensembling, test-time calibration, external optical flow, pose estimation, photometric routing, and a new foundation backbone.

## Proposed Method

### Complexity Budget

- **Frozen/reused:** Released SAV VDA feature extractor initially; SAV convolutional encoders, AAPC correlation, and recurrent disparity decoder initialized from the released checkpoint. IGEV supplies the design and an optional initialization teacher, not a second inference branch.
- **New trainable components:** One PGEM block containing hypothesis proposal, deformable evidence transport, evidence fusion, and fixed-budget pruning; one zero-initialized projection from memory statistics into the existing recurrent update.
- **Intentionally excluded:** Output fusion with PPMStereo/SAV, PostNet, calibration or pose networks, explicit RAFT flow, a separate monocular depth prediction, and global clip routing.

### System Overview

```text
left/right RGB video
        |
  SAV/VDA stereo-video features
        |
 per-frame stereo evidence proposals e_t(x,d)
        |
  PGEM: align previous {d_k, score_k, token_k}
        |  merge with current hypotheses
        |  prune to K persistent modes
        v
 posterior initialization + entropy/evidence embedding
        |
 existing SAV recurrent disparity update and upsampling
        v
 dense disparity video
```

### Core Mechanism: Persistent Geometry Evidence Memory

At quarter resolution, each pixel stores `K=8` hypotheses

`M_t(x) = {(d_t^k, s_t^k, z_t^k)}_{k=1}^K`,

where `d` is disparity, `s` is log evidence, and `z` is a compact correlation token. Current proposals are obtained from the stereo correlation evidence rather than from another model's final disparity.

For each previous hypothesis, a deformable transport head reads adjacent VDA video features and predicts `(delta_x, delta_y, delta_d, reliability)`. It therefore aligns memory in joint `(x,y,d)` space using only the RGB-derived internal features:

`d_tilde_t^k(x) = d_{t-1}^k(x + delta_x, y + delta_y) + delta_d`.

The transported hypothesis is rescored by current stereo evidence:

`s_tilde_t^k = s_{t-1}^k + log(reliability) + e_t(x, d_tilde_t^k)`.

Transported and newly proposed modes are concatenated, duplicate disparities are softly merged, and differentiable fixed-budget pruning retains K modes. Their normalized posterior gives an initialization, entropy, top-two margin, and a learned evidence embedding. These are injected into the existing 3D recurrent updater; the updater can refine the posterior estimate but no longer owns the only surviving hypothesis.

This is not output propagation: the transported object is a multimodal likelihood state, and every transported mode must be revalidated against the current stereo pair. Disocclusions and deformation are handled by low reliability and current-mode insertion.

### Supporting Training Mechanism: Geometry Evidence Masking

Without intervention, the network can ignore memory and solve each frame from current evidence. During training only, GEM masks or attenuates a subset of current disparity-evidence neighborhoods. Masks are sampled both uniformly and from RGB-derived low-texture/saturation regions. The clean unmasked forward pass is a stop-gradient teacher for posterior support, while the masked pass must recover the target disparity using temporal memory. No mask, teacher model, or extra signal is used at inference.

### Training Plan

1. **Pilot stage:** Freeze the pretrained feature encoders and ordinary SAV updater. Train PGEM and its zero-initialized updater projection on dataset-held-out folds drawn from datasets1--7. Use one seed and a sufficiently long schedule; do not tune on datasets8--9.
2. **Joint adaptation:** If the pilot clears the mechanism gate, unfreeze the correlation MLP and recurrent updater at a lower learning rate. Keep the VDA encoder frozen initially; LoRA is allowed only if full-core adaptation shows a clear capacity bottleneck.
3. **Final fit:** Freeze architecture, K, masking policy, schedule, and inference settings. Train one final seed-0 model using all datasets1--7. Run datasets8--9 once after checkpoint selection is complete.

The objective is

`L = L_sequence + lambda_nll L_volume_NLL + lambda_mask L_GEM + lambda_ent L_calibration`,

where `L_sequence` is the standard discounted multi-iteration disparity loss, `L_volume_NLL` supervises probability mass near ground-truth disparity, `L_GEM` matches the clean posterior support and final disparity under masked evidence, and `L_calibration` is a proper confidence calibration term rather than an entropy-minimization shortcut.

## Failure Modes and Diagnostics

- **Memory ignored:** masked and unmasked predictions are identical while memory gradients vanish. Detect through memory ablation and gradient norm; increase masking only within the preregistered range.
- **Wrong modes accumulate:** posterior entropy grows and old modes survive disocclusion. Detect using GT mode recall and reliability calibration; current-evidence rescoring and fixed K bound the failure.
- **Transport becomes hidden optical flow with no benefit:** joint-space offsets improve neither mode recall nor held-out EPE. Compare learned transport against identity transport and RGB-feature memory with matched parameters.
- **Gain comes only from more parameters:** compare to a width-matched ordinary SAV updater and a single-hypothesis PGEM control.

## Novelty and Elegance Argument

IGEV builds a powerful per-frame geometry volume but does not make it a temporal state. SAV stabilizes video features and recurrent updates but follows a selected disparity basin. BiDAStereo aligns local features and propagates motion; PPMStereo selects and weights frame-level memory. EndoPGEV instead makes a compact distribution over disparity hypotheses the recurrent object and aligns it jointly in image-disparity space. The paper has one claim: preserving ambiguity until temporal evidence resolves it is more robust than propagating a prematurely selected answer.

## Claim-Driven Validation Sketch

### Claim 1: Persistent multimodal evidence improves endoscopic video stereo accuracy

- **Minimal experiment:** Dataset-level held-out development within datasets1--7, followed by one frozen datasets8--9 test.
- **Baselines:** Released and source-trained SAV, PPMStereo, IGEV/DEFOM framewise, width-matched SAV, and the existing RGB-only output-fusion fallback.
- **Metrics:** EPE, Bad1/Bad2, metric depth MAE when computed by the evaluator, TEPE/DTCE, runtime, and memory.
- **Development gate:** At least 5% EPE and 8% Bad2 improvement over the strongest matched video baseline, improvement on at least five of seven held-dataset folds, and no temporal-metric regression.

### Claim 2: The gain comes from retaining and resolving hypotheses before collapse

- **Minimal experiment:** Matched ablation of single-hypothesis state, identity transport, output-disparity memory, RGB-feature memory, PGEM without GEM, and full PGEM.
- **Decisive evidence:** Full PGEM must improve top-K mode recall, reduce wrong-basin persistence after transient corruption, and beat every matched control in held-out EPE/Bad2.
- **Deletion check:** If GEM adds no independent gain, remove it from the paper rather than retaining a second weak contribution.

## Experiment Handoff Inputs

- **Must prove:** learned evidence memory beats output memory and generic feature memory; multi-hypothesis state is necessary; gain transfers across held datasets.
- **First implementation target:** a K-mode PGEM on top of SAV's existing quarter-resolution AAPC evidence, trained with frozen base weights.
- **First pilot data:** internal folds within datasets1--7 only; dataset8/9 loaders must not be instantiated.
- **Highest-risk assumption:** the correct disparity mode remains recoverable in current/nearby correlation evidence often enough for learned transport to exploit.

## Compute and Timeline Estimate

- **Pilot:** four parallel single-seed mechanism controls, approximately 8--16 A100 GPU-hours depending on volume resolution.
- **Promotion:** one longer joint-adaptation run plus held-fold confirmation, approximately 24--48 A100 GPU-hours.
- **Final fit:** all datasets1--7 after complete freeze, approximately 12--24 A100 GPU-hours.
