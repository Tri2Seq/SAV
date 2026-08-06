# Final Hostile Review

Score: 9.3/10

Verdict: `PROCEED`

All three round-2 blockers are resolved:

1. The cohort is correctly defined as a balanced 120-frame prefix: 20
   hash-locked official validation rows from each of six validation folders.
   Raw-to-processed mapping, split membership, train-folder disjointness, and
   per-file hashes are frozen.
2. Repository commits, three checkpoint hashes, and three split hashes are
   expected constants. Strict SAV load, exact DARES inventory, 24 A/B tensors,
   and 175 one-to-one base mappings are fail-closed requirements.
3. Prelaunch, score, and aggregate enforce canonical self-hashes, parent
   hashes, protocol/source/frame/metric/gate hashes before inference or metric
   access.

The group-cycle direction is unambiguous (`target_l <- source_p[l]`). Together
with native and zero controls, the macro gates, 4/6 per-sequence two-percent
gates, and per-sequence TCE limit, it is sufficient for this frozen
compatibility/specificity screen.

Authorized:

- exact merge utility;
- unit and protocol tests;
- prelaunch audit;
- six-sequence frozen validation-prefix score.

Not authorized:

- official test-folder confirmation;
- training;
- multiplier, layer, or Q/V search;
- additional controls;
- d8/d9 access;
- post-failure rescue.

Implementation red lines:

1. No inference before immutable-source, strict-load, 175-mapping, and FP32
   token-equivalence checks pass.
2. Graft only once from pristine SAV. Only 12 fused-QKV weights may change;
   K, biases, and every other parameter and buffer must remain byte-identical.
3. Score and aggregate validate the complete parent manifest chain before
   touching metrics. Any hash, frame mapping, branch map, or gate drift
   invalidates the screen.
