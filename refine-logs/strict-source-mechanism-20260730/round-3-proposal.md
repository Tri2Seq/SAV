# Round 3 Proposal: Dual Normalized AAPC

## Hypothesis

SAV's AAPC uses unnormalized group-wise dot products. Feature magnitude can
therefore alter candidate ranking under the left/right exposure and reflection
mismatch observed in all eight d6/d7 clips. A second magnitude-normalized cost
can preserve angular feature agreement without discarding the pretrained raw
cost.

## Mature Module

DCVSMNet (Neurocomputing 2025) builds separate group-wise and normalized
correlation volumes and reports its best released configuration with both.
The pilot ports only its normalized-correlation evidence into SAV's existing
AAPC. This component is prior art.

For each feature vector, use

\[
\bar f=\frac{f}{\lVert f\rVert_2+\epsilon},\qquad
C_{\rm norm}(p,q)=\langle\bar f^L(p),\bar f^R(q)\rangle.
\]

At each SAV scale, fuse it as an exactly neutral residual

\[
C=C_{\rm raw}+\tanh(10\alpha_s)\,
\frac{{\rm RMS}(C_{\rm raw})}{{\rm RMS}(C_{\rm norm})}\,C_{\rm norm},
\qquad \alpha_s=0.
\]

No backbone, selector, new updater, new loss, or output refiner is added.

## Pilot

Train only on d1--d5. Select on d6--d7. Compare the identical promoted
checkpoint and training budget with:

1. ordinary continuation;
2. dual normalized AAPC.

The gate requires aggregate EPE and Bad2 improvement, improvement on both d6
and d7 aggregates, and no regression on more than two of eight clips. If the
gain is below 3% relative EPE, the module is an engineering negative and is
not promoted to a doctoral mechanism.

Datasets 8 and 9 remain unread.
