# Final Result-to-Claim Review

## Verdict

- Cached-history mechanism: `claim_supported = no`.
- No-history transplant: `claim_supported = partial`, but the frozen
  advancement decision is `fail`.
- Confidence: high.

Cached history is contradicted. No-history beats ordered on combined d6/d7
and on d7 alone, consistent with the earlier cache-removal intervention.

## Supported Result

At seed 0 and 200 updates, frozen position-matched no-history StreamVGGT
features give a small, consistent SCARED improvement over VDA:

- Combined EPE improves by 4.245%, with 8/8 video directions positive.
- The previously unobserved d7 portion improves by 3.420%, with 4/4 positive.
- Bad2 and depth MAE improve.
- No-history beats ordered and singleton.
- Both evaluation-sampling bootstrap intervals exclude zero.

This is a configuration-specific low-single-digit engineering gain. It does
not meet the predeclared materially useful effect and is not a confirmed
thesis contribution.

## Prohibited Claims

- The 5% gate did not pass; 4.245% cannot be rounded into success.
- No material improvement, successful confirmation, general endoscopic
  transfer, seed robustness, or external validity is established.
- StreamVGGT features are not shown to be intrinsically superior stereo
  representations.
- Temporal K/V history does not help under this integration.
- Temporal consistency did not improve: DTCE changes from 1.112392 to
  1.135414 mm.
- The corrected eight-video result is not preregistered, unopened, or
  independent validation.
- A positive evaluation bootstrap cannot replace training-seed uncertainty or
  the failed effect-size threshold.

## Closure

The branch closes without additional seeds. More seeds could estimate a
sub-threshold effect but cannot retroactively pass the frozen confirmation
rule. A future independently motivated backbone study would be a new study,
not a continuation or rescue of this pivot.

The strongest permissible sentence is:

> In a seed-0, protocol-corrected and partially revealed SCARED validation, a
> frozen position-matched no-history StreamVGGT feature transplant reduced
> macro EPE by 4.25% with improvement on all eight valid videos, but failed
> the predeclared 5% materiality threshold; cached StreamVGGT history provided
> no benefit.

The next central thesis effort should begin with an endoscope-specific
correspondence-failure measurement and frozen-feature probe. CUT3R may be used
only as a bounded engineering screen after identifying an official,
semantically defensible feature interface.
