# Round 5 Refinement

The final review accepts that telemetry has been removed on the allowed
development split but rejects predictor-gauge coherence as the proven cause of
the real automatic/robot discrepancy. The proposal is therefore renamed and
reframed around the established result:

> Direct calibrated image-consistent transport removes framewise robot
> telemetry from endoscopic metric stereo memory while retaining nearly all
> matched kinematic-reference depth gain.

Scale equivariance remains a formal supporting proposition. The full revised
problem statement, algorithm, evidence, protocol, contribution boundary, and
claim-deciding experiments are in `FINAL_PROPOSAL.md` and constitute the final
round proposal.

Post-review code fixes also implement exact per-frame fallback for invalid pose
estimates, repair separate `fx/fy` use in the optional track path, save command
and anchor provenance, and freeze a minimal global solver-validity rule.
