# Problem Anchor

- **Bottom-line problem:** Build a stereo video depth model specialized for
  endoscopy that produces a large accuracy gain on all eight SCARED
  dataset8/9 sequences and can support a PhD-level central contribution.
- **Must-solve bottleneck:** Natural-image video priors do not transfer
  reliably to the device, illumination, texture, and large-disparity regime
  of endoscopy; prior selector and output-fusion mechanisms were unstable.
- **Non-goals:** Do not optimize theoretical novelty without a strong metric
  result. Do not rescue the rejected selector/gate/fusion family. Do not add
  modules merely to increase apparent complexity.
- **Constraints:** Use the four local A100 GPUs and seed 0 for pilots. Reuse
  mature pretrained modules wherever possible. Treat dataset8/9 as
  development data when trained on it, and do not describe same-data results
  as held-out performance. FlexEndoStereo is private static stereo, and the
  current NeRF pseudo-GT is not authoritative metric supervision.
- **Success condition:** First, a fixed method must deliver a material
  improvement in EPE, Bad1, and Bad2 across most dataset8/9 clips, with a
  realistic target of at least 10% EPE reduction over promoted SAV. Second,
  the gain must be attributable to one focused mechanism and survive at
  least clip-held-out or device-held-out evaluation before it is called a
  PhD-level contribution.
