# CUT3R Round 1 Hostile Review

## Scorecard

| Dimension | Score |
|---|---:|
| Problem Fidelity | 8.5 |
| Method Specificity | 6.5 |
| Contribution Quality | 3.0 |
| Frontier Leverage | 8.0 |
| Feasibility | 9.0 |
| Validation Focus | 7.5 |
| Venue Readiness | 2.5 |
| **Overall** | **6.3/10** |

**Verdict: REFINE**

This is close to an executable engineering screen, but it is not a
doctoral-level ready proposal. The direction does not need to be replaced,
but the spatial mapping has a P0 defect and direct replacement alone has a
low novelty ceiling.

## P0 Findings

1. Border replication is not an inverse crop. CUT3R never observes the
   cropped RGB border, so copying latent boundary values invents features.
   The two-stage fill and resize also leaves pixel-center, antialiasing, and
   odd-size crop behavior unspecified.
2. Use one frozen pixel-center affine sampler from the cropped latent to the
   SAV input canvas. Border behavior may be declared as padding, not
   restoration. Derive a binary valid mask from the same grid.
3. Apply the same crop/resampling operator to widened VDA before channel
   repetition. Require the primary gate on both the full image and the
   common valid ROI, eroded for the 4x4 attachment footprint.
4. Freeze the official integer resize/crop equations and a numerical
   preprocessing-audit tolerance.
5. The reset control must explicitly pass cloned `init_state_feat`, fixed
   `state_pos`, and cloned `init_mem` on every later frame. It must not use
   `view["reset"]`, which is applied only after the current output.
6. Assert stateful/reset equality of `feat_i`, `pos_i`, and `shape_i`, and
   assert later-frame reset pose features equal
   `pose_retriever.inquire(global_img_feat_i, init_mem)`.
7. Name the intervention "carried global state plus pose memory"; it does
   not identify the individual contribution of either component.
8. Initialize the widened attachment functionally from the released native
   attachment:

   `W128[:, 32g:32(g+1)] = W_native / 4`, `g=0..3`, and
   `b128 = b_native`.

   Repeated VDA is then initially function-equivalent to native VDA, apart
   from the explicitly matched spatial operator. Use the same initialized
   tensors for both CUT3R branches and keep parameters and optimizer states
   independent.
9. Define the epipolar probe and gain-erasure test numerically or remove the
   probe from the hard gate.
10. Expand the training protocol and define a numeric VDA-reproduction
    tolerance. Restore the required Problem Anchor and Simplicity Check.

## Claim Boundary

Stateful versus reset-state can cleanly identify whether carrying history is
useful. CUT3R versus VDA changes the pretrained representation, preprocessing,
feature rank, and attachment, so it supports only an operational replacement
claim. Even a successful screen is not yet a doctoral contribution; a later
method-level contribution must be reproducible and separately attributable.
