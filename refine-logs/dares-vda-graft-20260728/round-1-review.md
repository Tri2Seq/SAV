# Hostile Review Round 1

Score: 7.4/10

Verdict: `REFINE`

The exact equality of all 175 mapped spatial-backbone tensors substantially
removes the heterogeneous-backbone objection, but the protocol does not yet
establish DARES task-vector specificity.

The strongest alternative explanation is training-domain or training-frame
memory: DARES was adapted on SCARED, and the proposed d1/d2/d5 frames may be
present in its official training split. Reusing repeatedly inspected project
development clips also compounds selection bias.

Required revisions:

1. Record exact overlap with DARES train/val/test. Any overlapping cohort is
   only an in-sample compatibility screen.
2. Replace the gate-critical reverse-layer control. Reverse assignment does
   not match target-layer activation scale or semantic distance to VDA taps.
   Use fixed cyclic misassignment inside each three-block group:
   `[1,2,0,4,5,3,7,8,6,10,11,9]`. Reverse may remain diagnostic only.
3. Require at least 2% improvement on at least two thirds of sequences, not
   merely a strict numerical win, and require per-sequence TCE no worse than
   1.05 times native.
4. Verify fused Q/K/V layout, compare `Linear(W+B@A)` with the original DARES
   `W(x)+B(A(x))` on fixed tokens, record VDA tap shape/dtype/finiteness/RMS,
   and require every non-target parameter and buffer to be byte-identical.
5. Record checkpoint and repository provenance, the 175-tensor mapping,
   A/B tensor metadata and hashes, merge code hash, frame/GT hashes, and
   environment. Reject double graft. Audit, score, and aggregate must enforce
   parent-manifest hashes.

Frozen inference can authorize only a separate training proposal. It cannot
show that training will retain an initialization gain.

Implementation is not authorized until the protocol is revised.
