# Problem Anchor

Build an accurate stereo-video depth model for endoscopy from Stereo Any
Video (SAV). The primary benchmark is SCARED under the standard data boundary:
datasets 1--5 may be used for training and datasets 6--7 for method selection;
datasets 8--9
must never provide training samples, gradients, hyperparameters, checkpoint
selection, or routing thresholds. Dataset 8/9 is evaluated only after a recipe
is frozen.

The first accuracy target is a material improvement over promoted SAV
(`1.507658` macro EPE on d8k0--3/d9k0--3). The mechanism must also beat an
equal-budget continuation of the same checkpoint. Published components may be
reused directly, but prior work must be credited and cannot be renamed as the
doctoral contribution.

The current evidence rejects output selection, candidate-order loss,
radiance-orbit augmentation, generic backbone replacement, additive normalized
correlation, and output-level temporal stabilization. The dominant d7k3
failure is a local wrong-basin region that expands over time; global
scale/offset correction improves less than 3%. The next question is whether
frozen IGEV geometry evidence can rescue SAV before its video updater commits
to the wrong basin.
