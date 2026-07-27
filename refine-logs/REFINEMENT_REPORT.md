# Refinement Report

## What survived

- A frozen SAV anchor must always remain available.
- Correct alternatives exist in a compact local candidate bank.
- Two-camera/two-time loop evidence has large hard-clip oracle headroom.
- Multiple previous candidates and local tracks must be compared against
  one-step and propagation controls under matched learning and compute.
- Invalid/uninformative paths require an explicit null state and selective
  fallback.

## What was rejected

- Brightness-to-depth as a monocular cue.
- Raw disparity constancy as the sole transition.
- Anchor-relative residual constancy as uniquely better than raw disparity.
- A parameter-free random-descriptor path filter.
- Poetry or Hilbert's sixth problem as a mathematical derivation.

## Immediate implementation decision

Implement and train one compact PathEvidenceNet on the locked d1--5 cohort.
First train the per-frame and one-step controls, then recursive Quad-PATH. Do
not spend long compute on recursion unless candidate selection and one-step loop
evidence already improve held validation.
