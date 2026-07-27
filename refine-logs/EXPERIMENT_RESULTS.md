# Quad-PATH Initial Experiment Results

## Outcome

Quad-PATH does not currently support the intended cross-domain claim. It found
a real candidate-selection signal on the held d3/d4/d5 development clips, but
the selected model did not confirm on d6--7 or the already-used d8--9
diagnostic protocol. It also did not add value on top of the stronger adapted
SAV anchor. The branch is retained as a falsified, reproducible mechanism
study; the existing adaptation branch remains the fallback.

## What worked

The frozen SAV anchor had substantial local candidate headroom. A compact
PathEvidenceNet with a shared 16-dimensional projection, 16 local candidates,
an explicit anchor fallback, and a risk-aware objective improved all four
independent training seeds on the three-clip development aggregate:

| seed | anchor EPE | best selector EPE |
|---:|---:|---:|
| 0 | 2.0627 | 2.0379 |
| 1 | 2.0627 | 2.0580 |
| 2 | 2.0627 | 2.0461 |
| 3 | 2.0627 | 2.0608 |

The best seed also reduced Bad2 from 38.26% to 36.22%. This only became
positive after adding normalized expected disparity risk to the soft
candidate-classification loss. Classification alone reduced Bad2 but increased
EPE because rare wrong replacements produced a heavy error tail.

With K=8 and a threshold fixed to protect the easy d3k3 clip, recursive path
inference gave:

| system | EPE | Bad2 |
|---|---:|---:|
| frozen anchor | 2.0627 | 38.26% |
| per-frame selector | 2.0612 | 38.21% |
| one-step path | 2.0435 | 37.45% |
| recursive path | **2.0227** | **36.27%** |
| shuffled right-time edge | 2.0424 | 37.37% |

The recursive gain over matched controls was about 1%, below the preregistered
3% mechanism threshold. Other seeds were less stable, and a fully shuffled
right edge retained too much of the gain. The two-camera path attribution is
therefore not established.

## What failed

The validation-selected threshold did not transfer to the d6--7 diagnostic:
the frozen anchor scored 0.3342 EPE and recursion scored 0.3379. An explicit
90% current-observation / 10% path null mixture prevented temporal
overconfidence, but reduced the unique recursive gain to near zero.

On the already-used EndoDAV d8k0--3/d9k0--3 protocol, the null-mixture model
scored 0.3477 at the development-selected threshold versus 0.3464 for the
frozen anchor. Higher thresholds only recovered the unchanged anchor.

Recentring the same candidate mechanism on the much stronger adapted SAV
anchor also failed. Its development anchor EPE was 0.9503 at feature
resolution; every trained selector seed was non-positive, with safe thresholds
collapsing to zero coverage.

## Interpretation

The data support a narrower statement: local alternatives around a poor SAV
anchor contain correct disparities, and a risk-aware selector can exploit some
of them on matching hard domains. They do not support a general recursive
ambiguity-transport method. Once the anchor is strong, or the evaluation clips
are easy/different, the observable evidence cannot reliably decide when to
leave it.

The next mechanism should start from the already replicated five-seed finding
that useful endoscopic adaptation residuals concentrate at low temporal
frequencies. It must improve the strong short-adaptation weight-soup + LFRP
fallback under matched training and inference cost, rather than trying to
replace that anchor with local candidate selection.

## Data boundary

- Training: official EndoDAV d1--5 training clips.
- Development selection: d3k3, d4k3, d5k1.
- d6--7: now contaminated by mechanism diagnosis; not a confirmation set.
- d8k0--3/d9k0--3: exploratory, already used elsewhere in the repository.
- d8k4/d9k4: never read.
- DRENDS Seq03--14: never read.
