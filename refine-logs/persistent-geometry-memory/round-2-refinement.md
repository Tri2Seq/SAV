# Round 2 Refinement: Trustworthy Support Before Training

## Review disposition

The 6.3/10 review is accepted. The CSEA state remains promising, but no
training is authorized until a corrected support gate and a zero-training
causal survival gate pass. The earlier stride-4/8 SST experiments are relabeled
as out-of-path representation diagnostics. The `final PPMStereo MAP + K-1`
experiment is relabeled as post-hoc complementarity only; it cannot promote the
method.

## Corrected Gate 0

The promotable path now has three explicit feature modes:

- `framewise_s4`: exact raw PPMStereo `fnet` features;
- `framewise_s8`: exact average-pooled framewise features;
- `official_s16_sst`: the released 1/16 SST path, reported only as a noncausal
  diagnostic and never as support for a causal claim.

Datasets8--9 are rejected in code. PPMStereo predictions are generated in the
same process, from the same checkpoint and resized tensors, with shape and
frame-identity assertions. Both baseline and oracle use the same mask,
including positive finite target and prediction, and use per-frame averaging.

Candidate extraction now performs deterministic sequential NMS, retains a
validity mask for every atom, excludes unsupported slots from the oracle, and
fits a subpixel parabola only for finite interior peaks with strict negative
curvature. Boundary, plateau, and insufficient-mode cases fall back to the
integer peak without inventing a supported atom.

Gate 0 reports score-top1 error, correlation-only K=4 oracle, 1/2/4-pixel
recall, wrong-top1/correct-alternative frequency, at-least-1px improvement over
the matched PPMStereo baseline, valid mode count, latency, and peak memory.

The preregistered promotion condition is:

- oracle EPE at most 75% of same-run PPMStereo EPE; and
- at least 10% of pixels have score-top1 error above 2px while another retained
  mode is within 2px.

Failure stops CSEA before training.

## Corrected terminology

Until temperature and basin normalization are implemented, correlation values
are called **energies**, not likelihoods, and their accumulated values are
called evidence scores, not calibrated probability mass. If Gate 0 passes,
Gate 0b will use `log_softmax(C/tau)` with a fixed preregistered temperature and
will define basin mass by log-sum-exp over the bins assigned to each NMS mode.

## Gate 0b: temporal usability

Candidate support is necessary but insufficient. Before training, the exact
framewise K=4 modes will be transported with the intended causal left-feature
correspondence. Gate 0b measures correct-mode survival over one and multiple
steps, the wrong-top1/correct-alternative population before and after
transport, and whether accumulated current-pair evidence changes mode rank.
The route stops unless correct alternatives persist and genuine basin
reversals occur without GT selection.

## Integration constraint

The released PPMStereo `flow_init` branch is not assumed functional. A separate
smoke-tested adapter must establish sign, scale, shape, and exactly T aligned
outputs before Gate 1. Every Gate 1 control shares the same decoder; only K and
historical evidence retention differ.
