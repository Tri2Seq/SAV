# Correspondence-Commuting Surface Augmentation

## 1. Target

Explain why a radiance perturbation should be defined on a surface chart and
transported through stereo geometry, rather than sampled independently in the
two image planes.

The formal claim is label preservation and a commutation identity. It is not a
theorem that the augmentation must improve a neural network.

## 2. Invariant Object

The invariant object is the visible stereo correspondence:

\[
x_R = x_L-d(x_L).
\]

Let \(p\) be the surface point observed at \(x_L\) and \(x_R\). Let
\(W_d\) pull a right-view signal to the left chart:

\[
(W_d I_R)(x_L) = I_R(x_L-d(x_L)).
\]

Occlusions, collisions, and out-of-bounds samples are excluded from the formal
support. The implementation resolves collisions by frontmost disparity and
measures the retained support explicitly.

## 3. Shared Multiplicative Slice

Let \(a(p)\) be a bounded log-gain field defined on the visible surface. Its
left and right image actions are

\[
(\mathcal A_L^a I_L)(x_L)=e^{a(p)}I_L(x_L),
\]

\[
(\mathcal A_R^{a,d}I_R)(x_R)=e^{a(p)}I_R(x_R).
\]

The right action depends on disparity because the same surface field must be
projected to the right chart. On valid correspondences:

\[
\begin{aligned}
(W_d\mathcal A_R^{a,d}I_R)(x_L)
&=e^{a(p)}I_R(x_L-d(x_L))\\
&=(\mathcal A_L^a W_dI_R)(x_L).
\end{aligned}
\]

Therefore the augmentation commutes with the stereo warp:

\[
W_d\mathcal A_R^{a,d}=\mathcal A_L^a W_d.
\]

This is an exact identity under the stated visibility and multiplicative
assumptions. It implies that the correct-match log-ratio is unchanged:

\[
\log(\mathcal A_L^a I_L)
-\log(W_d\mathcal A_R^{a,d}I_R)
=\log I_L-\log(W_d I_R).
\]

The images change, but the augmentation does not manufacture a new
left--right mismatch at the labeled correspondence.

## 4. View-Asymmetric Extension

Real endoscopic views need not have equal response. Introduce bounded
view-specific residuals \(b_L(p)\) and \(b_R(p)\):

\[
(\mathcal A_v I_v)(\pi_v(p))
=e^{a(p)+b_v(p)}I_v(\pi_v(p)).
\]

The correct-match log-ratio changes by

\[
\Delta r(p)=b_L(p)-b_R(p).
\]

Geometry and the disparity label remain fixed, but brightness constancy is
deliberately violated inside a measured uncertainty orbit. This extension is
a statistical nuisance model, not a BRDF renderer.

## 5. Why the Controls Are Different

For independent image-plane fields \(u_L(x)\) and \(u_R(x)\), the commutator
residual is

\[
c_d(x)=u_L(x)-u_R(x-d(x)).
\]

Nothing constrains \(c_d\) to be a property of the matched surface point.
Similarly, shuffled transport replaces \(a(p)\) on the right by
\(a(\sigma(p))\):

\[
c_\sigma(p)=a(p)-a(\sigma(p)).
\]

Both controls can match marginal image statistics while injecting arbitrary
correspondence-level corruption. This yields the falsifiable ordering:

\[
\text{correct surface transport}
\succ
\text{shuffled or image-plane transport}
\]

when label-preserving appearance diversity, rather than raw perturbation
strength, drives generalization.

## 6. Training Objective

Let \(Q_{\mathcal S}\) be the finite strength orbit fitted from the SCARED
d1--5 domains. The current intervention minimizes

\[
\min_\theta
\mathbb E_{(I_L,I_R,d)}
\mathbb E_{\nu\sim Q_{\mathcal S}}
\left[
\ell\left(
f_\theta(\mathcal A_L^\nu I_L,
         \mathcal A_R^{\nu,d}I_R),
d
\right)
\right].
\]

This is orbit-averaged supervised adaptation. It is not claimed as
distributionally robust optimization.

## 7. Empirical Predictions

1. Correct transport should beat shuffled transport under the same fields,
   strength orbit, seed, optimizer, and labels.
2. If label-preserving surface diversity is the main mechanism, the shared
   slice can match the full view-asymmetric extension.
3. If artificial cross-view corruption is harmful, an image-plane right-view
   field can underperform the surface-coupled slice despite similar marginal
   radiance statistics.
4. A future material-track extension should improve temporal endpoints only
   if its field also commutes with inter-frame correspondence.

Seed-2 results support predictions 1--3, but multi-seed confirmation is still
running.

## 8. Scope and Open Risk

- The identity covers visible correspondences and a multiplicative slice.
- Additive highlights, clipping, nearest-pixel transport, and view-specific
  terms are approximations.
- The current AR(1) field is temporally smooth in the left image chart; it is
  not transported along material tracks.
- No accuracy or generalization theorem follows from commutation alone.
- If the multi-seed effect is unstable, the construction remains an
  environment-modeling observation rather than a retained learning method.
