# Focused Literature Grounding

This note records only the nearest methods needed to bound the claim.

## Closest Online Rectification Work

- Dang et al., *Continuous Stereo Self-Calibration by Camera Parameter
  Tracking*, IEEE TIP 2009. It recursively combines epipolar, trilinear, and
  reduced-order bundle-adjustment constraints with a robust iterated EKF.
  Sequence aggregation for stereo calibration is therefore established.
  https://doi.org/10.1109/TIP.2009.2017824
- Ling and Shen, *High-Precision Online Markerless Stereo Extrinsic
  Calibration*, IROS 2019. It fits a 5-DOF manifold model from per-frame sparse
  natural features, includes convergence covariance, and improves downstream
  dense stereo. Robust physical online extrinsic fitting is established.
  https://arxiv.org/abs/1903.10705
- Zhao et al., *Dive Deeper into Rectifying Homography for Stereo Camera
  Online Self-Calibration*, ICRA 2024. It derives rectifying-homography-specific
  optimization for single pairs and a global video solution. Video consensus
  over rectifying homographies is established.
  https://arxiv.org/abs/2309.10314
- Kumar et al., *Flow-Guided Online Stereo Rectification for Wide Baseline
  Stereo*, CVPR 2024. It builds cross-image-attention features and a correlation
  volume, predicts relative rotation, and trains through vertical optical flow.
  Learned correlation-based online rectification with downstream depth gains is
  established.
  https://openaccess.thecvf.com/content/CVPR2024/html/Kumar_Flow-Guided_Online_Stereo_Rectification_for_Wide_Baseline_Stereo_CVPR_2024_paper.html
- Gong et al., *Rectification-specific Supervision and Constrained Estimator
  for Online Stereo Rectification*, CVPR 2025. It combines a trained semi-dense
  matcher with a rectification-constrained homography estimator and directly
  supervises rectification-specific matching. Matcher plus constrained
  estimator is therefore not a novelty.
  https://openaccess.thecvf.com/content/CVPR2025/html/Gong_Rectification-specific_Supervision_and_Constrained_Estimator_for_Online_Stereo_Rectification_CVPR_2025_paper.html
- Liu and Kwon, *Efficient Depth Estimation for Unstable Stereo Camera Systems
  on AR Glasses*, CVPR 2025. It predicts rectifying homographies and injects
  rectification positional encoding into stereo depth. Joint unstable-camera
  rectification and depth is established.
  https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Efficient_Depth_Estimation_for_Unstable_Stereo_Camera_Systems_on_AR_CVPR_2025_paper.html

## Endoscope-Specific Evidence

- Hardner et al., *Guided Calibration of Medical Stereo Endoscopes*, ISPRS
  Archives 2022. It reports short- and long-term stereo-endoscope instability,
  including self-heating, and motivates regular recalibration. This supports
  the premise that endoscope calibration can drift, but it does not establish a
  dense sequence method.
  https://doi.org/10.5194/isprs-archives-XLIII-B2-2022-679-2022
- Furukawa et al., *2-DOF Auto-Calibration for a 3D Endoscope System Based on
  Active Stereo*, EMBC 2015. It performs intra-operative constrained
  calibration of a movable structured-light projector using a marker. It is
  endoscopic but uses active hardware and a different projector-camera system.
  https://www.cvg.ait.kyushu-u.ac.jp/papers/2014_2016/NO16_EMBC2015.pdf

## Novelty Boundary

The project cannot claim novelty for online calibration, temporal consensus,
correlation-derived matching, relative-rotation or homography prediction,
robust F/H fitting, or downstream stereo after rectification.

The only plausible delta is to maintain a calibrated posterior over residual
geometry and marginalize that posterior inside endoscopic stereo correlation,
so uncertain calibration widens the two-dimensional epipolar support and
posterior contraction narrows it over a causal prefix. This is a candidate
novelty, not a claim. It must first be justified by a real, stable residual and
must outperform point-estimate rectification at matched evidence and compute.
