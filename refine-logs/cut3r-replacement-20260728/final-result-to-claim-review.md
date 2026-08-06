# CUT3R Final Result-to-Claim Review

## Verdict

- `claim_supported`: no
- Confidence: high (0.98)
- Decision: close the CUT3R replacement direction

## Evidence Assessment

The implementation evidence is strong enough to conclude that the negative
result is real rather than an obvious wiring error. Exact preprocessing,
coordinate transforms, attachment validity, state isolation, first-frame
equivalence, later-frame history dependence, checkpoint reload, and
end-to-end backward execution all passed their preregistered audits.

The primary metric claim fails decisively. At step 200, stateful CUT3R obtains
EPE 3.71142 on the fixed development cohort, versus 3.31362 for the fresh VDA
run and 3.13031 for the widened VDA diagnostic. The valid-ROI comparison gives
the same ordering. Bootstrap intervals strongly favor a degradation rather
than an improvement. The step-150 checkpoint also fails, all three held
directions fail, and Bad2/MAE do not provide a compensating result.

The stateful mechanism claim also fails. Reset-history CUT3R is approximately
3.1% better than stateful CUT3R, so the imported recurrent state is harmful
under this protocol. No history-specific benefit can be claimed.

## Interpretation Limits

The fresh VDA sentinel differs from its archived value by 3.306%, beyond the
preregistered 0.5% tolerance. Re-evaluating the archived checkpoint exactly
reproduces its old result, locating the drift in the fresh training trajectory
rather than the evaluator. This limits confirmatory interpretation, but it
cannot rescue CUT3R because CUT3R loses to both the fresh and archived native
VDA references by a large margin.

The widened VDA result is diagnostic only. Repeating the attachment weights as
`[W/4, W/4, W/4, W/4]` preserves the initial function but not AdamW training
dynamics: four independently updated groups alter the effective summed update
and weight-decay behavior. Its apparent improvement is therefore confounded
with optimization and cannot support a representation-width claim.

## Supported Claims

- A frozen CUT3R DPT latent can be integrated into SAV with an audited spatial
  contract and reproducible state handling.
- Under the registered single-seed pilot, direct CUT3R replacement degrades
  stereo accuracy.
- CUT3R history is harmful relative to reset-history inference in this setup.

## Unsupported Claims

- CUT3R improves endoscopic stereo matching.
- Recurrent scene state improves temporal or spatial accuracy.
- A wider attachment alone explains the widened VDA diagnostic.
- More seeds, longer training, or final-test evaluation would reverse the
  failed mechanism gate.

## Routing Decision

Do not run additional seeds, longer training, d6/d7 expansion, d8/d9 final
tests, alternate CUT3R hooks, adapters, or hyperparameter rescue. The next
candidate must first measure an endoscope-specific correspondence failure
before adding a trainable mechanism. The highest-priority measurement is
sequence-consistent residual epipolar misalignment; binocular PSF asymmetry is
the next fallback if that signal is absent.
