# Quad-PATH Experiment Plan

## Protocol

- Train PathEvidenceNet: SCARED d1--5 EndoDAV train keyframes.
- Select architecture/threshold: d3k3, d4k3, d5k1.
- Internal confirmation: d6--7 keyframes, never used for training/selection.
- Primary endpoints: disparity EPE and Bad2 on identical valid pixels.
- Secondary: alternative coverage, candidate support, temporal error, runtime,
  memory, null/fallback rates.

## Milestones

### M0 — Sanity (must run)

1. Cache frozen SAV VDA+fnet features and ±12 px candidate scores for one d1
   train clip and one validation clip.
2. Overfit the per-frame selector on one clip.
3. Verify loss decreases, predictions use dataset GT, JSON output parses, and
   GPU memory is bounded.

Success: training loss decreases by at least 50% and the training-clip decision
EPE beats the frozen anchor.

### M1 — Learnable per-frame selection (must run)

Cache all d1--5 train, three selection, and d6--7 confirmation clips. Train four
independent seeds of the exact same candidate scorer.

Controls:

- frozen SAV anchor;
- parameter-free stereo-score selection;
- learned per-frame PathEvidenceNet.

Success: mean validation EPE improves over the anchor, both hard validation
clips improve, and d3k3 degrades by less than 0.5% at a globally selected
risk--coverage threshold. Confirm the locked threshold on d6--7.

Stop if the selector is negative across all seeds; temporal recursion cannot
repair an unlearnable current candidate decision without changing the evidence
model.

### M2 — Path attribution (conditional must run)

Train matched variants with identical PathEvidenceNet capacity and objective:

1. one-step multi-cycle;
2. BiDA-style descriptor propagation;
3. recursive Quad-PATH.

Use K=8 for initial viability and K=16 only after a positive K=8 result.

Success: recursion beats the strongest matched control by at least 3% relative
EPE, improves Bad2, and loses most incremental gain under shuffled right-time
edges.

### M3 — Locked confirmation and transfer

Lock all choices, evaluate d6--7 internal confirmation, then retrain once on
d1--7. Evaluate the existing d8--9 protocol and DRENDS. Keep d8k4/d9k4 and
DRENDS Seq03--14 closed until the full recipe is frozen.

## Compute budget

| milestone | GPUs | estimate |
|---|---:|---:|
| M0 | 1 | <0.5 GPU-hour |
| M1 cache | 4 | <1 GPU-hour |
| M1 four seeds | 4 | 2--4 GPU-hours |
| M2 | 4 | estimate after K=8 runtime sanity |

## Failure policy

Do not add a second foundation model, optical-flow network, SAV fine-tuning, or
broad hyperparameter sweep to rescue a negative mechanism result.
