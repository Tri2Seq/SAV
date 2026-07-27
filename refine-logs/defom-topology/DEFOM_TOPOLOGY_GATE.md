# DEFOM local-topology gate

Date: 2026-07-27

## Question

Does the released DEFOM-Stereo Middlebury model order local disparity
candidates substantially better than released Stereo Any Video on the official
SCARED datasets 1--7 training split? A positive result was required before
using DEFOM as a matching-evidence teacher.

## Frozen probe

- 24 official EndoDAV training keyframes, one frame per keyframe.
- Images resized to 256 x 320.
- Nine candidates at offsets -4 through 4 around the ground-truth disparity.
- The positive candidate is the zero-offset candidate.
- SAV uses its exact AAPC local evidence; DEFOM uses level-0 correlation
  evidence. Raw margins are not compared across models because their scales
  differ.

## Result

| model | support pixels | candidate misorder | mean absolute offset |
|---|---:|---:|---:|
| released SAV | 59,380 | 0.841849 | 1.700303 |
| DEFOM Middlebury | 59,380 | 0.831273 | 1.696379 |

DEFOM reduces candidate misorder by only 1.26% relative and mean candidate
offset by 0.23% relative. This is too small to support the causal claim that
DEFOM's endoscopic advantage comes from superior local cost topology.

## Decision

**FAIL.** Do not implement online DEFOM feature or cost-volume distillation
from this evidence. DEFOM remains a useful framewise spatial-expert control,
but its final prediction quality cannot be attributed to this local candidate
ordering probe.
