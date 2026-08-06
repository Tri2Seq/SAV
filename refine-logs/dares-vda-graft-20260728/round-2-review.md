# Hostile Review Round 2

Score: 8.8/10

Verdict: `REFINE`

The method is focused and the group-cycle control is sufficiently fair for
this engineering-specificity screen. The assignment must be written
unambiguously as `target_l <- source_p[l]`.

The 4/6 per-sequence two-percent gate, macro five-percent EPE gate, macro TCE
limit, and per-sequence TCE limit are appropriately strict.

Three revisions still block implementation:

1. Define the cohort as the balanced 120-frame prefix selected from all six
   validation folders, not the complete validation cohort. Freeze split-file
   hashes and explicitly handle selected prefix frames not present as official
   validation rows.
2. Write expected checkpoint hashes and repository commits into the protocol.
   Require strict SAV load, exact DARES key inventory, and one-to-one
   inventories for the 24 A/B tensors and 175 base mappings.
3. Make every parent/protocol/source/branch/frame/GT mismatch an immediate
   score or aggregate failure, and save each result's canonical self-hash.

After these textual changes, implementation of prelaunch and frozen scoring
may proceed. Training remains unauthorized.
