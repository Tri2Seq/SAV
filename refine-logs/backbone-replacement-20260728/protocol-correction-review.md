# Protocol-Correction Review

## Authorization

`protocol_correction_authorized: yes` (confidence: high).

Excluding k5 is forced by objective input incompatibility: one frame cannot
satisfy either the 20-frame evaluation or `T=5`. This authorizes a corrected
audit, not restoration of the original confirmation status.

## Scientific Status

The original 10-video confirmation is invalid and unexecutable, rather than
an empirical pass or fail. The d6 portion is revealed: no-history has macro
EPE 1.033665 versus VDA 1.109080, a 6.80% gain with 4/4 directional wins.
An eight-video aggregate is therefore partially observed and cannot be called
preregistered, unopened, or independent confirmation.

The corrected result may only be described as protocol-corrected,
branch-locked, partially revealed validation. The d7 portion was not observed
by the failed run, but every corrected gate is necessarily post-selection.

## Corrected Gates

All combined eight-video conditions are required:

1. No-history improves equal-sequence macro EPE over VDA by at least 5%.
2. No-history improves EPE on at least 5/8 videos.
3. Macro EPE improves separately on d6 and d7.
4. Combined macro Bad2 and depth MAE improve.
5. No-history macro EPE is lower than ordered and singleton.
6. The paired two-level bootstrap 95% relative-EPE-gain interval has a lower
   bound above zero.

The previously unseen d7 portion must independently satisfy:

1. At least 5% macro EPE gain over VDA.
2. EPE improvement on at least 3/4 d7 videos.
3. Improved d7 macro Bad2 and depth MAE.
4. Lower d7 macro EPE than ordered and singleton.
5. Paired d7-only bootstrap 95% lower bound above zero.

Both bootstraps use 10,000 fixed-seed paired replicates, resampling sequences
and complete `T=5` windows within each sequence. They quantify only evaluation
sampling uncertainty.

## Execution Order

Both k5 static pairs are excluded from all video metrics. Repeating a static
frame would fabricate temporal input. They may only be used in a separately
labeled static diagnostic.

Rerun d6 first to produce complete JSON. Every branch EPE must reproduce the
disclosed value when rounded to five decimals. Any mismatch stops the process
before d7. If d6 reproduces, d7 may be opened once with frozen code,
checkpoints, gates, and bootstrap seed.

Claim A remains rejected. Even if every corrected gate passes, Claim B remains
partial pending additional seeds, full-duration persistence, and a genuinely
unused external cohort.
