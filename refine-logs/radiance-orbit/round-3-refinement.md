# Round 3 Refinement

## Problem Anchor

Estimate accurate and temporally stable metric depth from stereo endoscopic
video. Use SCARED datasets 1--7 for training and datasets 8--9 for testing
following the EndoDAV split, with DRENDS as the secondary transfer benchmark.
Start from the released Stereo Any Video checkpoint and preserve its natural
video prior. The required advance is a mechanism that beats both released SAV
and equal-budget long SCARED fine-tuning; it may not rely on a test-time teacher,
checkpoint ensemble, oracle gauge, or output filter.

## Anchor Check

- Original bottleneck: view-asymmetric endoscopic radiance corrupts local
  correspondence evidence, and existing positive results remain explainable by
  ordinary fine-tuning.
- Why the revised method still addresses it: the correction changes only the
  mathematical reduction used to train the same local robust-order mechanism.
- Reviewer suggestions rejected as drift: pixel-conditioned adversaries,
  normalization modules, projected ascent, and added temporal losses remain
  excluded.

## Simplicity Check

- Dominant contribution: clip-level empirical DRO over exact local candidate
  evidence under a surface-coupled radiance family.
- Component removed: the per-pixel environment adversary.
- Why the remaining mechanism is smallest: one coherent worst environment is
  selected and is also the only adverse clip passed through SAV recurrence.

## Changes Made

### 1. Aligned objective and implementation

- Reviewer said: mean of per-pixel maxima cannot be implemented by re-encoding
  one clip.
- Action: compute each environment's common-mask mean candidate loss and take
  the maximum across coherent clip environments.
- Reasoning: this exactly matches the stop-gradient two-pass algorithm and the
  empirical ambiguity set \(\Delta_K\).
- Impact: the finite risk bound is now
  \(\max_k R_k\le\mathcal L_{\rm SCR}/\log2\).

### 2. Closed mask and scale wording

- Reviewer said: candidate luminance validity must cover all negative
  locations, and the loss is not scale-free.
- Action: require valid luminance at the left center and all nine right
  candidate locations for every environment, apply the 70% gate per clip and
  scale, and rename the loss a margin-free logistic ranking surrogate.
- Reasoning: no clipped negative can make ranking artificially easy.
- Impact: log feature norms and metric singular values as diagnostics only.

## Revised Proposal

The full revised proposal is the complete `Revised Proposal` in
`refine-logs/radiance-orbit/round-2-refinement.md`, updated in place only for
the two corrections above. Its Problem Anchor, uncertainty construction,
candidate interface, adapter, training stages, validation gates, stop rule, and
compute budget are unchanged. The canonical objective is now:

\[
\bar\ell_k=|\Omega|^{-1}\sum_{p\in\Omega}\ell_k(p),
\qquad
k^\star=\operatorname{stopgrad}\arg\max_k\bar\ell_k,
\qquad
\mathcal L_{\rm SCR}=\bar\ell_{k^\star}.
\]

Both the method and augmentation-only control use this same clip selection; only
the method adds \(\mathcal L_{\rm SCR}\) to the clean and selected-worst
sequence losses.
