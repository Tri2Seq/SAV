# DARES-to-VDA Exact LoRA Graft: Round 2 Refinement

Date: 2026-07-28

This document supersedes the cohort and provenance wording in round 1. All
method, metric, and advancement-gate definitions not changed here remain
frozen as written in `round-1-refinement.md`.

## Expected immutable sources

- StereoAnyVideo repository commit:
  `176f064d37fcacc1af348442328e8491b87f580e`
- DARES repository commit:
  `51dbeb4dda09f86f409d9e3c8865d8c3a6c13d6d`
- SAV checkpoint SHA-256:
  `04a56e5ccc9694429ae1c5f26ff3e926c8e4fb475d06efeb36a10d651422da6a`
- VDA-S checkpoint SHA-256:
  `13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609`
- DARES checkpoint SHA-256:
  `7cc3e4f01198f078457582dc7847668bf98c0f52f50d6fd794227c6989175dd4`
- DARES train split SHA-256:
  `1c3b5fe3558ac8502dbc8916ee61f7d81441f2a989c3973d681c115eb1a66055`
- DARES validation split SHA-256:
  `5b9bb701556d874fbf62a5a27c76527356e53897bdc8587050fa8c0b912db5e0`
- DARES test split SHA-256:
  `ac74f330b6d02077e6a8ca224d28b1394083efd9ea2111b2148630033bc93f76`

Dirty-worktree state is recorded for provenance but does not fail the audit
because both repositories contain pre-existing user files. The exact source
files used by the probe are content-hashed.

Any mismatch in an expected commit or immutable-source hash fails prelaunch.
SAV must load strictly. The DARES checkpoint must have an exact expected key
inventory with no missing, unexpected, or duplicate logical tensor. The 24
LoRA A/B tensors and 175 base mappings must each be one-to-one.

## Exact 120-frame validation-prefix cohort

This is not the complete DARES validation cohort. It is a balanced prefix of
120 rows: 20 rows from every one of the six official validation folders.

The audit parses the hash-locked validation split and sorts numeric frame IDs
inside each folder. For all six folders, the frozen first 20 official row IDs
are exactly `2..21`:

- `dataset2/keyframe3`
- `dataset3/keyframe3`
- `dataset4/keyframe3`
- `dataset5/keyframe3`
- `dataset6/keyframe3`
- `dataset7/keyframe3`

For each official raw frame ID \(r\), the existing SCARED preprocessing
convention resolves processed index \(r-1\). Thus every sequence uses
processed files `000001.png` through `000020.png`, divided into four
non-overlapping T=5 windows.

Prelaunch must:

1. Parse all train, validation, and test rows from the hash-locked files.
2. Assert all 120 `(folder, raw_frame_id)` selections occur in validation.
3. Assert none of the six selected folders occurs anywhere in train.
4. Assert every selected raw left image and every resolved processed left,
   right, and GT file exists.
5. Record the official row, raw path, processed mapping, and SHA-256 of every
   selected processed left, right, and GT file.

The screen is DARES-train-folder-disjoint but remains same-dataset,
validation-selected evidence. It cannot support external generalization.

## Unambiguous group-cycle control

Let

```text
p = [1, 2, 0, 4, 5, 3, 7, 8, 6, 10, 11, 9]
```

For each target block `l`, assign:

```text
target_l <- source_p[l]
```

for both Q and V deltas. Correct graft uses `target_l <- source_l`.

## Fail-closed manifest chain

Prelaunch writes a canonical protocol manifest and its canonical SHA-256.
Canonical JSON uses sorted keys, UTF-8, and compact separators.

Every score invocation receives the expected prelaunch result hash and
protocol hash explicitly. Before loading images or a GPU model, it immediately
fails if any of these differ:

- prelaunch canonical self-hash;
- protocol hash;
- expected repository commits;
- checkpoint and split hashes;
- probe and merge source hashes;
- branch names or group-cycle map;
- sequence raw-row list;
- processed left/right/GT paths and hashes;
- metric and gate definitions.

Every score file stores its parent prelaunch hash, protocol hash, immutable
source hashes, exact frame manifest, and a canonical self-hash computed with
the self-hash field omitted.

Aggregate receives the expected prelaunch and protocol hashes. Before reading
any metric value, it fails if any score file has a mismatched:

- canonical self-hash;
- parent prelaunch hash;
- protocol hash;
- repository, checkpoint, split, or source hash;
- branch map;
- sequence or frame/GT manifest;
- metric definition.

The aggregate result also stores a canonical self-hash. A mismatch is a hard
failure, never a warning or a reason to continue with partial files.

## Authorization boundary

After one final hostile review, this revision may authorize only:

- exact merge utility implementation;
- unit and protocol tests;
- prelaunch audit;
- the six-sequence frozen validation-prefix screen.

It does not authorize DARES official test-folder confirmation, training,
layer or multiplier search, additional controls, d8/d9 access, or any
post-result rescue.
