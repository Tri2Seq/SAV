# Refined Proposal: Likelihood-Prior Stereo Video Posterior

## Anchor Check

The fixed gate remains EPE at most `1.356892`, simultaneous Bad1 and Bad2
improvement, and all-three wins on at least 6/8 d8/d9 clips. Target-trained
d8/d9 evaluation remains development-only; the central claim requires a
locked clip- or device-held-out result.

## One Committed Mechanism

At each half-resolution query, represent disparity correction as a discrete
local posterior whose log density is factorized into two terms:

```text
posterior = current-frame stereo likelihood + video temporal prior.
```

The stereo likelihood comes only from rectified left/right evidence in the
current frame. The prior comes only from SAV's temporally informed recurrent
state. This separates what the current stereo pair observes from what the
video model expects.

## Exact Tensor Interface

```text
D_sav       [BT,1,H,W]       promoted SAV output in native-pixel units
F_L2/F_R2   [BT,64,H/2,W/2]  exposed BasicEncoder layer1 activations
Z_L2/Z_R2   [BT,16,H/2,W/2]  shared 1x1 projection and L2 normalization
H4          [BT,128,H/4,W/4] SAV final recurrent state
H2          [BT,16,H/2,W/2]  projected bilinear H4
E           [BT,9,H/2,W/2]   scalar candidate dot-product likelihood
B           [BT,9,H/2,W/2]   temporal-prior logits
R2          [BT,1,H/2,W/2]   residual in native disparity pixels
```

For `k in {-4,...,4}` and `Delta=1` native pixel:

```text
d0_2 = resize(D_sav,H/2,W/2)
d_k  = d0_2 + k
x_R2 = x_L2 - d_k/2
E_k  = dot(Z_L2(x_L2), Z_R2(x_R2))
B_k  = prior_head(H2,Z_L2)
p_k  = softmax_k(E_k/tau + B_k)
R2   = sum_k p_k * k
D    = D_sav + alpha * resize(R2,H,W)
```

`alpha` is initialized to zero for exact baseline equivalence. Candidate
sampling is chunked over time/spatial tiles and stores only `E`, never
`[BT,K,C,H,W]`.

## Headroom Gate

The loose bounded-residual oracle is reported only as a ceiling. The
decision uses the exact nine candidates, valid right-image coordinates, and
the same half-resolution grid used by the deployed head:

1. nearest-candidate EPE/Bad1/Bad2 oracle;
2. top-1 and top-3 rank of the nearest-GT candidate under frozen `E`;
3. rate at which the frozen likelihood selects any candidate improving the
   baseline by at least one pixel.

Proceed only with at least 20% macro oracle EPE headroom, all-three potential
on at least 6/8 clips, and an improving-candidate selection rate above 55% on
at least 6/8 clips.

## Controls

- promoted SAV and matched continued training;
- likelihood only (`B=0`);
- temporal prior only (no `E`);
- generic concatenation MLP;
- parameter-matched half-resolution correlation/recurrent refinement;
- proposed additive log-posterior.

The factorization is unsupported if the generic extra refinement is within
1% relative EPE.

## Simplicity Check

There is one deployed residual posterior head and one explicitly exposed
half-resolution activation from the existing shared encoder. No teacher, new
backbone, selector, ensemble, uncertainty branch, or auxiliary loss is part
of the initial mechanism.

