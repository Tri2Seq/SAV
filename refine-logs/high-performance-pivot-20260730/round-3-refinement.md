# Refined Proposal: Cross-Resolution Epipolar Evidence Innovation

## Thesis

A pretrained stereo-video matcher should be corrected only by epipolar
evidence that becomes observable at a finer spatial resolution than its
original matching representation.

## Representation

For nine native-pixel candidates `d_k=D_sav+k`, `k in [-4,4]`, compute
candidate-centered evidence at half and quarter resolution:

```text
C_half_k    = E_half_k - E_half_0
C_quarter_k = E_quarter_k - E_quarter_0
I_k = C_half_k/tau_half - stopgrad(C_quarter_k/tau_quarter)
```

`I_k` is the **epipolar evidence innovation**: evidence appearing at half
resolution after removing the coarse evidence already consumed by SAV.

The correction energy is

```text
B = Conv1x1(ReLU(Conv3x3(concat(project(H4), project(F_L2)))))
logits_k = B_k + I_k
p_k = masked_softmax(logits_k)
R = sum_k p_k*k
D = D_sav + resize(R)
```

There is no Bayesian or temporal-only-prior claim. `B` is simply the learned
video-context energy. Invalid right-image candidate coordinates receive
`-inf` before softmax. The center candidate receives a fixed positive
initial bias; deployed residual support remains exactly `[-4,4]`.

## Locked Pilot

- Expose shared `BasicEncoder.layer1` left/right tensors
  `[BT,64,H/2,W/2]`.
- Shared `64->16` descriptor projection with L2 normalization.
- `128->16` hidden projection, one `3x3` 32-channel fusion convolution, and
  one `1x1` nine-logit output.
- Fixed global temperatures selected once from the frozen descriptor
  diagnostic.
- Freeze all SAV tensors. Train only projections and the context-energy head
  with the existing robust disparity loss; no auxiliary loss.
- Chunk candidate sampling and retain only scalar evidence.

## Stage-0 Gate

1. Exact support-matched candidate oracle: at least 20% macro EPE headroom
   and all-three potential on at least 6/8 clips.
2. Frozen descriptor-only top-1 or fixed-temperature softargmax: at least 3%
   macro EPE gain, no material Bad1/Bad2 regression, and improvement on at
   least 6/8 clips.

If the first passes and the second fails, `layer1` is not a usable stereo
descriptor and the learned head is not enlarged to hide the failure.

## Decisive Controls

- raw half-resolution evidence;
- half plus quarter evidence;
- proposed half-minus-quarter innovation;
- compute-matched unconstrained joint fusion using identical tensors;
- native SAV and matched continued training.

The evidence-innovation claim requires at least 3% relative macro EPE over
the strongest conventional fusion, no Bad regression, and consistent
clip-level wins. The original final gate remains EPE at most `1.356892`,
both Bad metrics improved, and at least 6/8 all-three wins.

## Simplicity Check

One finer encoder activation is exposed and one local correction energy is
learned. No new backbone, teacher, selector, ensemble, uncertainty head, or
auxiliary loss is introduced.

