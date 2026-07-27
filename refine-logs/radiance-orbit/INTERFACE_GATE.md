# SCR-DRO Interface Gate

Date: 2026-07-27

## Implemented

- One shared linear matching adapter:
  \(F'=(I+BA)F\), 128 channels, rank 8, 2,048 parameters.
- The adapter acts after concatenating 32 VDA and 96 convolutional matching
  channels and before AAPC; fixed pooling carries it to all three scales.
- Exact center-left candidate reader for AAPC channels 36--44 inside each of
  four 81-channel groups.

## Verified

Nine focused tests pass:

1. zero initialization is bit-exact identity;
2. factorized and materialized 1x1 projections agree;
3. the candidate reader selects the exact \(a=0\) channel rows;
4. the first backward pass reaches \(B\) but correctly gives zero gradient to
   \(A\);
5. an impulse correspondence verifies \(b^\star=+\epsilon\) under AAPC's
   sampler convention;
6. positive disparity forward-warps a surface field in the correct direction;
7. the renderer is reproducible and shape preserving;
8. shared and shuffled transport yield distinct right-view environments;
9. after one update to \(B\), gradients reach \(A\) as intended.

A complete released-SAV forward pass before and after enabling the adapter
measured:

| check | result |
|---|---:|
| maximum absolute output difference | 0.0 |
| matching channels | 128 |
| trainable adapter parameters | 2,048 |

Python compilation and all nine focused tests pass. The LAS environment does
not currently include the `pytest` executable, so the pure test functions were
run directly under the same environment.

## Not Yet Claimed

This verifies only the architecture, renderer, and candidate-coordinate
interface. M1 subsequently passed for the sampled strength orbit. It does not
establish that sampled SCR-DRO improves candidate ordering or final endoscopic
disparity; the matched one-clip augmentation-only versus candidate-order pilot
is running.
