# Autonomous Research Review

Started: 2026-07-30T07:45:22+08:00

Objective: determine whether the current endoscopic video stereo method
constitutes PhD-level innovation, then implement the smallest high-impact
fixes and re-review for at most four rounds.

## Round 1 (2026-07-30T07:52:00+08:00)

### Assessment (Summary)

- Score: 3/10 for PhD-level innovation; 2/10 for a top venue
- Verdict: NOT READY
- Key criticisms: severe adaptive overfitting; a one-positive-clip router;
  standard engineering composition; fragile component attribution; inadequate
  independent/statistical evidence; missing full video and efficiency metrics

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. Score: 3/10 for PhD-level innovation

Top-venue score: 2/10, clear reject. The 8.321% development-set EPE gain is useful engineering progress, but it is not yet evidence of a novel, general method.

## 2. Verdict: NOT READY

Route F is an aggressively optimized benchmark-development recipe. It cannot currently support a thesis-level methodological claim, a generalization claim, or a competitive comparison. The same-setting d9k3 controls are worthwhile, but they establish only that the continuation helps one repeatedly inspected clip.

## 3. Critical weaknesses ranked by severity

1. **Severe adaptive overfitting to eight clips.** Dataset8/9 was used for model screening, threshold selection, resolution selection, iteration selection, LightGlue selection, and final route selection. The files expose at least ten expert heights, nine recurrent-update settings, and a LightGlue grid of 12 matcher configurations across multiple correction variants. “Frozen before combination test” does not solve this because freezing occurred after GT-based selection on the same benchmark-development clips.

2. **The router is supported by one positive routed clip.** With threshold 192, only d9k3 enters the expert branch, so the current “regime router” is observationally equivalent to a d9k3 special case. The threshold lies conveniently just below d9k3’s p95 and above all other clips. Lower thresholds hurting d9k1/d9k2 supports avoiding indiscriminate expert use, but does not establish that p95 predicts expert benefit on unseen clips.

3. **The active contribution is engineering composition, not PhD-level innovation.** Full-core continuation, crop-size specialization, conditional resolution, early recurrent exit, a released stabilizer, and sparse affine calibration are individually standard operations. No new architecture, objective, estimator, optimization method, or validated general routing principle is present. A better score is not itself a research contribution.

4. **Component attribution is fragile and concentrated.** Of the 0.095266 px gain over the promoted checkpoint, approximately 74.4% comes from replacing d9k3, 3.2% from BiDA on the ordinary branch, and 22.5% from LightGlue. LightGlue regresses d8k0, d8k3, and d9k2; its d8k1 improvement alone is larger than its total net gain. Critically, d9k2 has the highest reported LightGlue inlier ratio, 0.878, and a low median residual, yet worsens by 0.140 px. Thus the available unsupervised fit diagnostics do not identify harmful calibration.

5. **Statistical evidence is inadequate.** There is one adaptation seed, eight highly correlated clips from only two datasets, and 20 adjacent frames per clip. Five of eight clips improve over the promoted checkpoint. Even a naïve paired clip-level t-interval for final-minus-promoted EPE is approximately `[-0.288, 0.098]` px, crossing zero; this is not a formal uncertainty analysis, but it illustrates how little independent evidence exists.

6. **Evaluation is incomplete for a video stereo system.** Route F lacks full-clip evaluation, temporal metrics, depth metrics, uncertainty summaries, runtime, VRAM, latency by branch, and a fair complexity comparison. The router requires an initial h512 SAV pass and a second expert inference for routed clips, while ordinary clips add BiDA and every clip adds SuperPoint/LightGlue. Accuracy remains primary, but this cost must be disclosed.

Scientifically, p95 is a coherent candidate observable, but its threshold is post-selected and unvalidated. The exact h224/iters2 setting is plainly post-selected on d9k3. Frozen BiDA is conceptually coherent but empirically negligible. LightGlue affine calibration is geometrically reasonable, but its configuration is GT-selected, ungated, and demonstrably unreliable per clip. The overall composition is therefore overly post-selected.

## 4. Minimum concrete fix for each weakness

1. **Freeze Route F completely and evaluate it once on untouched sequences.** Use all frames from predeclared unseen keyframes or datasets, not adjacent held-out frames from the same clips, and one external stereo-endoscopy dataset. Permit no threshold, height, iteration, matcher, or gate changes after seeing those results.

2. **Establish the router independently of d9k3.** Run both branches on every available source-validation and untouched target clip, plot expert-minus-ordinary EPE against prediction p95, and report routing accuracy and regret relative to an oracle. Select the threshold, height, and iteration count entirely on disjoint datasets1–7 validation data, preferably with leave-one-dataset-out training because the current expert saw all datasets1–7.

3. **Either elevate the router into a general method or reduce the claim to an engineering chapter.** The minimum method-level package is a source-selected, GT-free regime policy with a clear algorithm, compared against always-standard, always-expert, random routing, fixed-resolution, and oracle routing, then demonstrated on at least two backbones or two independent datasets.

4. **Produce a locked factorial ablation on unseen data:** promoted SAV; resolution/early-exit only; expert continuation; BiDA; LightGlue; and the full composition. Learn a calibration gate using source-only data and test whether it prevents regressions. If no observable gate predicts benefit, remove LightGlue. Remove BiDA as well unless its tiny gain replicates.

5. **Run at least three independent promoted/expert continuation seeds.** Report paired per-clip deltas, hierarchical confidence intervals with clips as the primary independent unit, leave-one-clip-out macro EPE, routing stability, and the fraction of clips improved. Frame-level bootstrap alone is pseudoreplication.

6. **Perform the cheap reporting work before further method search.** Evaluate full clips and report EPE, Bad1/Bad2, depth MAE/RMSE/AbsRel, temporal consistency, per-branch FPS, end-to-end latency, peak VRAM, and parameter/storage costs. Compare against promoted SAV and the strongest released baselines under one locked protocol.

## 5. What is genuinely novel/supportable now versus merely engineering composition

Supportable now: this exact post-selected recipe obtains 1.412392 macro EPE on the declared dataset8/9 development clips; the d9k3 same-setting control shows that large-crop continuation improves over the promoted checkpoint beyond resolution and early exit alone; broad datasets1–7 adaptation is better than training only on high-p95 source clips; and LightGlue fitting itself does not read GT at deployment.

Potentially novel but not established: prediction-tail statistics as a GT-free signal for conditional inference in endoscopic stereo, and the observation that a low-resolution early-exit expert can outperform longer high-resolution inference in a difficult disparity regime.

Merely engineering composition: the present fixed 192 threshold, h224/iters2 choice, frozen BiDA application, SuperPoint/LightGlue affine fit, and their assembly around SAV. There is presently no evidence that these choices transfer, no causal evidence that “large disparity” is the governing mechanism, and no support for generalization or state-of-the-art claims.

## 6. A proposed one-sentence thesis claim that would become defensible after the minimum fixes

With all choices fixed using source-only validation, a prediction-tail-conditioned routing policy that invokes a broadly adapted low-resolution early-exit expert for high-disparity endoscopic clips improves SAV stereo accuracy on previously unseen SCARED and external endoscopic sequences, with temporal stabilization and sparse self-calibration providing independently validated complementary gains.

</details>

### Actions Taken

- Ran the frozen expert recipe with seeds 1 and 2 and evaluated all eight
  dataset8/9 clips under the same height-224/two-update setting.
- Evaluated both branches on all 24 usable datasets1--7 clips and tested the
  frozen normalized-disparity router against always-promoted, always-expert,
  random, and oracle routing.
- Replaced the unsupported pixel-threshold theory with a falsifiable physical
  analysis. The exact identity
  `rho95 = Q95(d)/W = (fx/W) B / Q05(Z)` motivates a scale-free near-field
  statistic, but the proposition that expert benefit is monotone in `rho95`
  was tested and rejected.
- Tested mature GT-free Census and ZNCC epipolar reprojection selectors on
  source, target, and external data.
- Ran a locked external static-stereo evaluation on all 284 pairs from the
  eight predeclared private FlexEndoStereo sequences. No temporal method was
  applied because its views are sparse and discontinuous.
- Audited one continuous private NeRF-pGT sequence before treating it as
  metric ground truth.
- Computed a clip-stratified bootstrap and leave-one-clip-out analysis for all
  Route F stages. This demoted LightGlue from the scientific core.
- Directly folded the released EndoDAV `weights_2` SSB adapters into SAV's
  matching VDA-S MLPs and ran zero-training sentinels.

### Results

- Expert continuation is directionally reproducible. Under identical
  height-224/two-update inference, promoted SAV has 1.583457 macro EPE;
  expert seeds 0/1/2 have 1.529242, 1.531660, and 1.536035. Their mean is
  1.532312 with sample SD 0.003443. All three improve d9k3, but the
  seed-plus-clip hierarchical 95% interval for the mean reduction is
  `[-0.00702, 0.11882]` px and still crosses zero.
- The normalized-p95 mechanism fails on source. Across 24 clips, Spearman
  correlation between `rho95` and expert-minus-promoted EPE is 0.155
  (`p=0.470`). Frozen `rho95>0.15` worsens 2.758179 to 2.805825 EPE; the
  largest-p95 d7k3 clip worsens by 3.7542 px under the expert.
- Frozen ZNCC-5 branch selection improves source EPE from 2.758179 to
  2.604692 (5.56%) and reaches 91.67% routing accuracy, but transfers to
  neither target nor device. It selects no expert on dataset8/9, missing the
  useful d9k3 branch, and selects no expert on FlexEndoStereo.
- On FlexEndoStereo, promoted/expert/frozen-rho route EPE is
  8.624269/7.799697/7.638046. The predeclared route improves EPE by 11.435%,
  but Bad1 worsens by 2.951 percentage points and Bad2 by 4.729 points. The
  expert lowers large error tails while increasing the number of small
  threshold violations; this is not an across-metric win.
- The NeRF-pGT audit finds a clear scale mismatch: sparse epipolar-match
  `dx/disp` median is 2.479 and the best tested photometric warp factor is
  2.25. These labels are unsuitable as authoritative metric GT and are
  restricted to noisy temporal diagnostics.
- On the dataset8/9 development clips, expert+BiDA reaches 1.433779 EPE,
  improves 7/8 clips, and has a clip-stratified 95% delta interval
  `[-0.2144, -0.0020]`. Adding LightGlue lowers the mean to 1.412392 but
  improves only 5/8 and changes the interval to `[-0.2597, 0.0259]`.
  LightGlue is therefore an optional development-set post-process, not the
  core claim.
- Released EndoDAV SSB transfer is negative: promoted d8k0 changes
  0.861194 to 0.862490, promoted d9k3 changes 3.229704 to 3.308707, and the
  retained expert d9k3 changes 2.663045 to 2.732284.

### Status

- Continuing to Round 2. The evidence now supports a reproducible expert and
  an external EPE effect, but it falsifies the proposed universal p95 or
  photometric router.

## Round 2 (2026-07-30T08:54:20+08:00)

### Assessment (Summary)

- Score: 3/10 for PhD-level innovation; 2/10 for a top venue
- Verdict: NOT READY
- Key criticism: evidence quality improved, but the routing mechanism was
  falsified and no central method survives beyond the expert recipe

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. Score: 3/10 PhD innovation and top-venue score

PhD-level innovation: **3/10**. Top-venue score: **2/10, clear reject**. Evidence quality improved, but the central proposed novelty, universal p95-conditioned routing, was falsified. What remains is a reproducible low-resolution continuation recipe, not yet a new method.

## 2. Verdict: NOT READY

The work is now a substantially better empirical study, but not a PhD-level methodological contribution. The locked Flex result validates that the expert can reduce mean EPE out of domain; it does not validate the proposed routing mechanism, and it exposes an adverse Bad1/Bad2 tradeoff.

## 3. Which Round1 criticisms are resolved, partially resolved, or unresolved

1. **Adaptive overfitting: partially resolved.** Flex was locked and evaluated on all 284 pairs, so the external EPE effect is meaningful. However, h224/iters2, crop size, training length, and the p95 threshold were still selected through SCARED development. Flex is private, static, and evaluated with only expert seed 0.

2. **One-positive-clip router: resolved by falsification, not validation.** The 24-source-clip study decisively rejects universal p95 routing: wrong-direction nonsignificant association, a harmful frozen threshold, and catastrophic failure on the largest-rho source clip. This criticism cannot now be answered by retaining the same mechanism.

3. **Weak novelty: unresolved.** Full-core continuation with larger crops and low-resolution early exit remains a training/inference recipe. The mathematical p95 identity is correct but does not imply model-benefit monotonicity, and that implication is empirically false.

4. **Fragile component attribution: largely resolved.** The factorial evidence correctly identifies resolution/early exit and expert continuation as the substantive d9k3 effects, BiDA as tiny, and LightGlue as unstable. Demoting LightGlue was necessary.

5. **Single-seed uncertainty: partially resolved.** Three experts give a tight macro SD and all improve d9k3. However, the hierarchical interval still crosses zero, and external transfer was tested only with seed 0.

6. **Incomplete evaluation: partially resolved.** Flex supplies all-pair static external EPE and Bad metrics, and the NeRF label audit prevents an invalid claim. There is still no public external benchmark, continuous-video validation of the active method, or convincing across-metric improvement.

## 4. Remaining critical weaknesses ranked

1. **There is no surviving central method.** p95 routing and ZNCC routing are falsified cross-domain; LightGlue is demoted; BiDA is negligible. The remaining expert is ordinary continuation plus an aggressively selected inference setting.

2. **The expert improves large-error tails by spreading smaller errors.** On Flex, always-expert EPE improves from 8.6243 to 7.7997, but Bad1 and Bad2 worsen by 7.35 and 10.14 percentage points. Even the route worsens them by 2.95 and 4.73 points. This is not merely metric noise; it indicates smoothing or bias that exchanges widespread local accuracy for fewer catastrophic errors.

3. **The external routing result lacks a coherent mechanism.** The frozen p95 route beats both branches in Flex EPE, but p95-benefit correlations are only 0.225/0.333, with one false positive and one false negative among eight sequences. Since the same rule fails on 24 source clips, the Flex result is more plausibly contingent threshold luck than evidence for a transferable principle.

4. **The exact expert recipe remains target-selected.** External transfer partially rehabilitates h224/iters2, but it was found through a dense d9k3 sweep. No disjoint source validation selected that operating point, and the source expert is worse than promoted on average.

5. **External evidence is narrow and non-reproducible.** Flex is private, contains only eight reconstructed static sequences, and its GT depends on calibration, registration, reconstruction, and interpolation. It supports a laboratory cross-domain observation, not a public benchmark claim or a video-method claim.

6. **The statistically strongest SCARED core is partly cosmetic.** Expert+BiDA obtains a negative stratified interval largely because BiDA adds tiny improvements across ordinary clips while the routed expert changes one large clip. BiDA contributes only 0.00305 px macro EPE, too small to carry scientific meaning without temporal evidence.

## 5. MINIMUM next fixes for Round2

1. **Stop searching for another global clip statistic.** The source and external results show that branch complementarity is spatial, not reliably identified by p95 or aggregate photometric cost.

2. **Test one predeclared frequency-separated fusion using existing predictions:**  
   `d_fused = d_promoted + alpha * LP(d_expert - d_promoted)`.  
   Select `alpha` and one low-pass scale using dataset-level cross-validation on datasets1–7, optimizing a fixed joint criterion over EPE, Bad1, and Bad2. Freeze it before SCARED/Flex evaluation. This directly tests whether the expert supplies useful low-frequency correction while promoted SAV preserves fine local accuracy.

3. **If fixed fusion fails, make the minimum trainable contribution a lightweight residual fusion module.** Freeze both branches and train only a small per-pixel gate/residual head using branch disagreement, left-right consistency, photometric residual, and local disparity gradients. Train with dataset-held-out validation and losses for both EPE and Bad1/Bad2. Do not fine-tune the backbones until this mechanism passes.

4. **Require one seed-0 gate before expansion:** the fused model must beat both promoted and expert on source-held-out data for EPE, Bad1, and Bad2, and improve at least 6/8 sequences. Only then run three seeds and locked Flex evaluation.

5. **Evaluate the final frozen method on one public external stereo-endoscopy dataset.** Private Flex can supplement this result but cannot be the sole generalization evidence. Do not tune on the public set.

6. **Do not spend Round2 on more p95 theory, ZNCC variants, LightGlue grids, SSB strengths, or additional released-module grafts.** Those directions have either been falsified or have insufficient expected impact.

## 6. Whether to retain or kill each

- **Expert: RETAIN as a component.** Its same-setting SCARED effect is reproducible and its external EPE improvement is real. It is not yet a standalone method because of the Bad1/Bad2 regression.

- **p95 route: KILL as a thesis mechanism.** Keep the Flex result as a locked empirical observation or baseline, but do not describe p95 as a general expert-benefit predictor.

- **BiDA: KILL from the scientific core.** A 0.003 px macro contribution without temporal validation does not justify the module or its narrative burden. It may remain as an implementation-side optional postprocess.

- **LightGlue: KILL from the core and headline.** Its development mean is better, but its clip interval crosses zero and its diagnostics fail to identify harmful corrections. Report it only as optional post-selection or an ablation.

- **ZNCC selector: KILL as a cross-domain selector.** Its source result does not transfer to either SCARED development or Flex. Retain it only as a negative control demonstrating photometric selector failure.

## 7. The strongest honest thesis-level claim currently supportable

Broad datasets1–7 continuation produces a reproducible low-resolution, early-exit SAV expert that reduces mean disparity EPE in the difficult SCARED development regime and on a locked private static endoscopy dataset, but no tested GT-free selector reliably identifies when to use it across domains, and its external EPE gain trades against substantially worse Bad1/Bad2 accuracy.

</details>

### Actions Taken

- Tested the predeclared frequency-separated residual fusion
  `d_f = d_p + alpha * Gaussian_sigma(d_e - d_p)` on datasets1--7 only.
- Selected `alpha` and `sigma` from the fixed 16-point grid by the mean
  held-dataset objective across seven leave-one-dataset-out folds. Dataset8/9
  and FlexEndoStereo were not read for selection or evaluation.

### Results

- The frozen setting is `alpha=0.25, sigma=4`, with mean held-dataset joint
  objective `J=1.002944`; values above one mean regression against promoted
  SAV.
- Source macro EPE improves from 2.758179 to 2.680138 (2.83%) and Bad2 from
  33.243746% to 33.062911%, but Bad1 worsens from 54.818283% to 54.913086%.
- Only 12/24 clips improve all three metrics versus promoted SAV, below the
  predeclared 18/24 acceptance threshold. Only datasets4 and 5 improve under
  the nested held-dataset evaluation.
- The proposed frequency mechanism is also falsified: the expert has lower
  low-frequency error on only 5/24 clips, and the expected joint pattern
  (expert better at low frequency, promoted better at high frequency) holds
  on only 3/24 clips.

### Status

- Rejected fixed frequency fusion and did not run it on dataset8/9 or Flex.
- The GT-only per-pixel oracle shows enough headroom to justify one
  lightweight frozen-branch gate. On source, the endpoint/convex oracles
  improve EPE by 26.86%/32.68%; on dataset8/9 development they improve EPE
  by 21.36%/25.28%, with simultaneous 19.64%--33.54% gains in Bad1/Bad2.
- Oracle selection is spatially structured rather than independent pixel
  noise: adjacent branch decisions agree on 87.13% of source and 85.76% of
  dataset8/9 pixel pairs. These GT-reading values are unattainable diagnostic
  bounds, not method results.
- Trained the single predeclared 267,577-parameter spatial mixture gate in
  seven dataset-held-out folds. The gate uses normalized branch predictions
  and disagreement, disparity gradients, left grayscale, and two epipolar
  reprojection residuals; both SAV branches remain frozen.
- The gate fails source transfer. Promoted/gated macro EPE is
  2.758179/2.762714, Bad1 is 54.818283%/55.823112%, and Bad2 is
  33.243746%/33.802631%. It improves all three metrics on only 6/24 held
  clips, versus the predeclared 18/24 requirement.
- Held-dataset joint objective improves only on datasets3--5 and regresses on
  datasets1, 2, 6, and 7. The gate was therefore rejected without target or
  Flex evaluation and without a hyperparameter rescue sweep.
- Continuing to Round 3 review. The central unresolved fact is now precise:
  large, spatially coherent per-pixel branch complementarity exists, but it
  is not identifiable from the tested disparity/appearance observables.

## Round 3 (2026-07-30T09:36:48+08:00)

### Assessment (Summary)

- Score: 2/10 for PhD-level innovation; 1/10 for a top venue
- Verdict: NOT READY
- Key criticism: the GT oracle is not a method, and no deployable central
  mechanism survived source-held-out evaluation

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. 评分

- **PhD 创新：2/10**
- **顶会：1/10，明确拒稿**

分数下降的原因不是负结果多，而是 Round 2 后连候选核心方法也没有了。GT oracle 的 21–25% EPE 上界不能计入方法成绩；它只证明“事后读 GT 可以选得更好”，这是任何两个非完全同误差模型都可能出现的现象。

## 2. 结论

**NOT READY**

目前没有可部署、可迁移、具有新意的中心方法。频域融合失败，空间 gate 失败，p95 与 ZNCC 已失败，BiDA 与 LightGlue 不应进入核心。剩下的是一个标准训练得到的低分辨率 early-exit expert，以及若干无法实现的 oracle 上界。

## 3. Round 2 建议的状态

1. **固定频率融合：已完成并被证伪。** 最优冻结配置的 LODO `J=1.00294>1`；只在 datasets4/5 改善，预期频率关系仅 3/24 clips 成立。不能再解释为参数没调好。

2. **轻量空间 gate：已完成并被证伪。** 严格七折 LODO 下 EPE、Bad1、Bad2 全部退化，仅 6/24 clips 三指标同时改善。datasets1/2/6/7 明确失败，不是接近通过。

3. **“空间互补可学习”：未解决，且当前证据偏向否定。** 约 86% 邻接一致性只表示 oracle 标签低总变差，不表示输入中存在可迁移判别信号；现有 gate 已证明输出、梯度、灰度和重投影残差不足以识别它。没有随机场、常值块或形态学基线时，86% 本身也不算强结构证据。

4. **避免 target/Flex 救援调参：已执行。** 失败 gate 没有打开 dataset8/9 或 Flex，这是正确的停止行为，但不产生正贡献。

5. **公开外部验证：仍未解决。** Flex 是私有静态数据，且已经被观察过；后续只能称 branch-locked stress test，不能再称全局 untouched test。

## 4. 目前唯一最强可支持结论

GT-only 诊断表明 promoted SAV 与低分辨率 early-exit expert 存在空间平滑的像素级误差互补，但这种互补既不能由所提频率机制解释，也不能由已测试的输出、外观和光度信息跨数据集识别；可部署正证据仍仅限于 expert 对 d9k3 和私有 Flex 平均 EPE 的改善，并伴随 Flex Bad1/Bad2 明显退化。

这是一条有价值的经验边界，不是博士级方法贡献。

## 5. 下一步，按预期指标收益排序，最多两个

1. **直接做 dataset8/9 目标域适应，使用现有成熟 SAV 全核心训练路径。** 不再造模块。采用一个预声明配方，先做八折 leave-one-clip-out 目标域适应，要求 held clip 的 EPE、Bad1、Bad2 同时改善；通过后再用全部 d8/d9 训练最终模型，并只在 Flex 做一次前瞻性比较。dataset8/9 此后只能是训练/开发集，不能再报作测试成绩。该路线最可能真正提高准确率，但创新性仍接近零。

2. **只允许一次“内部证据”kill-shot。** 冻结两个分支，直接读取 SAV 原生 correlation pyramid、recurrent hidden/update state 和 VDA 多尺度特征，接一个成熟开源分割解码器，如 SegFormer/UPerNet/DPT decoder，预测连续混合权重。禁止继续使用手工 confidence 特征，禁止宽度、阈值或 loss sweep；在 datasets1–7 做同样 LODO，必须总体三指标全胜且至少 18/24 clips 三指标同时改善，否则永久终止 mixture/gate 路线。

不要再试 p95、ZNCC、Census、LightGlue 诊断、频率 cutoff 或当前 gate 的变体。

## 6. 应转向哪条路线

**若首要目标是 dataset8/9 准确率，应转向直接适应。** source LODO 已说明，从 datasets1–7 学一个可迁移 selector 的成功概率很低。Flex 可以作为这条新适应配方的预声明外测，但因为其历史结果已经可见，只能提供有限的前瞻证据；论文仍需要一个新的公开外部测试集。

**若首要目标是博士创新，只值得再试一次 VDA/SAV 内部相关与特征不确定性。** 当前 gate 没有访问模型内部匹配证据，因此这不是同一 gate 的调参救援。但它必须是一次性、预注册的机制试验；失败后不能再声称 oracle headroom 暗示可学习融合。

## 7. “新场表示/开宗立派”判断

**没有数据基础。**

当前数据只显示两个 disparity 输出存在 GT 可见的互补误差，没有证据表明需要新的场变量、持续三维状态、4D 表示、辐射场或场级动力学。此前 StreamVGGT、VGGT、CUT3R、DA3、ViGeo 和多种时空移植均未建立优势。oracle 的空间平滑性更不能推出“新场表示”：它甚至尚未证明误差分区能从图像或内部特征中被识别。现在宣称开宗立派属于从一个不可实现的上界直接跳到表示理论，答辩时会被立即击穿。

</details>

### Actions Taken

- Added only the dataset-root and dataset-ID inputs needed to run the existing
  SAV adaptation path on dataset8/9.
- Ran the predeclared eight-fold leave-one-clip-out direct adaptation with
  seed 0, 100 steps, learning rate `1e-5`, 256x512 crops, and no new module.
- Evaluated one fixed equal ensemble of promoted and adapted predictions. The
  weight was fixed at 0.5; no interpolation sweep was run.

### Results

- Raw adapted LOCO EPE improves from 1.507658 to 1.461184 (3.08%) and Bad2
  improves from 19.292084% to 18.706178%, but Bad1 worsens slightly from
  46.125963% to 46.197766%. Six of eight clips improve all three metrics, so
  the raw model misses the predeclared across-metric acceptance rule.
- The fixed equal ensemble reaches 1.474084 EPE, 45.904459% Bad1, and
  18.769531% Bad2: gains of 2.23%, 0.48%, and 2.71% over promoted SAV. It
  improves all three metrics on 6/8 clips and passes the engineering gate.
- The positive result is target-domain adaptation, not a novel mechanism.
  Dataset8/9 is training/development data under this protocol.
- Training the frozen recipe on all eight development clips reaches 1.422088
  EPE, 44.794684% Bad1, and 18.145142% Bad2 (5.68%, 2.89%, and 5.95% better
  than promoted SAV). This is same-data development performance, not
  held-out evidence.
- External transfer fails on all metrics. On private FlexEndoStereo,
  promoted/adapted/fixed-equal EPE is 8.624269/9.764901/9.040448; Bad1 is
  76.370470%/81.163099%/78.881507%; Bad2 is
  59.183120%/66.158343%/62.713094%. Target adaptation therefore overfits the
  SCARED development domain and cannot support a generalization claim.

### Status

- Closed direct target adaptation as a general method. The only remaining
  Round 3 experiment is the predeclared internal-evidence mechanism test. No
  output-confidence variants will be considered.
- Exposed the final-quarter-resolution native SAV evidence from both frozen
  branches: the 32-channel VDA decoded feature, 128-channel correlation
  feature, and 128-channel recurrent update state. Default SAV inference is
  unchanged, and a sentinel cache check reproduced the promoted disparity
  exactly.
- Trained one fixed 18,817-parameter evidence gate in seven
  leave-one-dataset-out folds. The head is
  `concat576 -> Conv1x1(32) -> GroupNorm -> GELU -> Conv3x3(1) -> sigmoid`;
  each fold uses seed 0, 1,000 steps, AdamW, and only SmoothL1 supervision on
  the fused disparity. Dataset8/9 was not read.
- Source-LODO macro promoted/expert/fusion EPE is
  2.796099/2.919776/2.694437, Bad1 is
  52.194485%/58.159925%/51.893809%, and Bad2 is
  29.547185%/34.783819%/29.041715%. Thus fusion improves promoted EPE by
  3.64%, Bad1 by 0.58%, and Bad2 by 1.71%, while beating both branches on all
  three aggregate metrics.
- The improvement is not stable enough for the predeclared claim: only
  12/24 held clips improve all three metrics versus promoted SAV, below the
  18/24 threshold. Datasets2, 6, and 7 regress on all aggregate metrics;
  datasets4 and 5 improve promoted SAV but do not dominate the expert.
- The internal-evidence gate is therefore rejected and the mixture/gate
  route is permanently closed. It was not evaluated or rescued on
  dataset8/9 or FlexEndoStereo.

## Round 4 (2026-07-30T10:48:22+08:00)

### Assessment (Summary)

- Score: 2/10 for PhD-level innovation; 1/10 for a top venue
- Verdict: NOT READY
- Key criticism: neither the unstable internal-evidence gain nor
  target-specific adaptation provides a transferable central method

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. PhD 创新与顶会评分

- **PhD 创新：2/10**
- **顶会：1/10，明确拒稿**

内部 evidence gate 的宏平均改善不足以加分，因为它未通过预注册的稳定性门槛，也未进入目标或外部评测。直接适应属于标准工程操作，并且外部三指标全部退化。

## 2. 最终裁决

**NOT READY**

MAX_ROUNDS=4 后应停止当前路线的救援。现有工作可以构成一章严谨的工程与负结果研究，但不能作为博士论文的核心创新，也不具备顶会主方法资格。

## 3. Round 3 建议完成度

1. **dataset8/9 直接适应：完整执行，作为通用方法被证伪。**  
   LOCO 固定 ensemble 相对 promoted 仅改善 EPE 2.23%、Bad1 0.48%、Bad2 2.71%，6/8 clips 三指标同时改善。全数据训练的 5.68% EPE 增益只是同数据开发成绩。Flex 上 adapted 和 ensemble 的 EPE、Bad1、Bad2 全部明显退化，证明目标域过拟合。

2. **内部原生证据 gate：完整执行，按预注册规则被拒绝。**  
   18,817 参数 gate 使用 VDA decoded feature、correlation feature 和 recurrent update state，不再依赖手工 confidence。LODO 宏平均三指标超过两个分支，但仅 12/24 clips 同时超过 promoted，远低于 18/24 门槛；datasets2、6、7 三指标全部退化。

3. **停止 gate 调参：已完成。**  
   没有查看 d8/d9、没有 Flex 救援、没有宽度或 loss sweep。这个分支应永久关闭。

4. **协议仍有一个审计缺口。**  
   内部 gate 中 promoted source 指标为 `2.7961/52.194/29.547`，而此前 matched source 指标为 `2.7582/54.818/33.244`，expert 指标却保持一致。即使接受当前折内 matched 比较，这个未解释的 promoted 基线变化也禁止把 3.64% 与此前结果直接拼接。

## 4. 有价值和不能声称的证据

有价值的证据：

- 内部相关与 recurrent state 比输出、灰度和光度特征更有信息，首次实现了 source-LODO 宏平均 EPE、Bad1、Bad2 同时改善。
- 该收益高度集中于 datasets4/5，在其他数据集近乎恒等或退化，说明内部证据主要识别了数据域级差异，尚未实现稳定的像素级 oracle 逼近。
- 直接适应在 SCARED 域内产生小幅 LOCO 改善，但 Flex 全退化，清楚暴露了跨设备域偏移。
- GT oracle 只能作为分支互补性的诊断上界。

不能声称：

- 不能声称 gate 稳定、可迁移或达到 oracle headroom。
- 不能声称 target adaptation 泛化。
- 不能声称跨数据集、跨设备、视频时序或 SOTA 优势。
- 不能把 d8/d9 全数据训练的 1.4221 EPE 当作测试结果。
- 不能把 Flex 私有静态结果包装成公共 benchmark 或视频证据。
- 不能把大量负结果本身包装成算法创新。

## 5. 是否达到博士级创新

**没有。**

当前唯一新候选是内部 evidence mixture gate，但它按预先设定的稳定性标准失败，并表现出明显的数据集依赖。其余正结果是 full-core adaptation、固定 ensemble、分辨率变化和 early exit，均为标准工程组合。

博士级贡献至少需要一个可复现、可迁移、具有明确机制的正方法。当前三者均不具备：方法未通过门槛，跨域失败，机制也没有从“内部 evidence 有时有用”推进到可验证的一般原理。

## 6. 最强诚实结论

SAV 的 promoted 与低分辨率 expert 分支存在显著但强烈依赖数据域的误差互补；原生 correlation、VDA 特征和 recurrent state 能在 source-LODO 宏平均上提取少量收益，但无法稳定改善多数 clips，而对 dataset8/9 的直接监督适应虽带来小幅域内收益，却在私有 Flex 外测上全面退化，因此目前没有可支持的跨域融合或适应方法。

## 7. MAX_ROUNDS 后最高期望收益路线

停止 selector、gate、融合权重和后处理搜索。最高期望收益不是再换一个 head，而是**数据中心的多设备监督训练**：继续使用成熟 SAV 主干，获得具有可靠标定的多设备真实内镜立体数据，在设备级划分上训练和验证，并保留一个从未查看的设备或公共数据集作为最终测试。当前失败模式首先是域覆盖不足，而不是缺少更复杂的门控网络。

**没有任何数据基础提出新 SDF 或新场表示。** 现有结果没有证明 disparity 表示是瓶颈，没有可靠连续相机位姿、跨时刻场一致性、遮挡拓扑或可复现的三维残差结构；NeRF pseudo-GT 还存在约 2.25 倍尺度错误，VGGT、CUT3R、DA3、ViGeo 等场景表示方向也未显示优势。此时提出新场表示不是顺着证据发展，而是另起一个尚无观测支撑的新项目。

</details>

### Final Status

- The four-round auto-review loop is complete with a final verdict of
  NOT READY.
- The current selector/gate/fusion family is closed. Further work should not
  rescue it with target-set tuning.

### Protocol Audit

- The promoted-source discrepancy identified by the reviewer is resolved.
  The old `/tmp/promoted_source_predictions` cache was downloaded from
  `predictions/sav_long500_train_seed0`; its recorded generation command used
  `checkpoints/scared_endodav/long500_plain/model_000500.pth` at height 512
  and 20 iterations. It was therefore incorrectly labelled as promoted.
- The internal-evidence cache used the actual promoted checkpoint,
  `checkpoints/vda_lora_promotion/control_fp32_224_lr3e5_500/model_000500.pth`,
  also at height 512 and 20 iterations. Its weights match the retained
  promoted checkpoint, and its dataset8/keyframe0 disparity matches the
  existing promoted target cache exactly.
- Consequently, the two promoted source metric triplets must not be
  concatenated. The internal-evidence LODO comparison remains internally
  matched, while the earlier frequency/output-gate experiments apply to the
  mislabeled `long500_plain` reference. This correction does not change the
  final rejection because the true-promoted internal gate still misses the
  predeclared 18/24 stability requirement.

## 2026-07-31 — Kinematic Metric Memory, Round 3 Raw Review

## Round 3 Verdict

- **博士创新：5/10**
- **证据强度：6/10**
- **顶会评分：4/10，Weak Reject**
- **判断：这是可辩护的核心假设，还不是可辩护的核心论文贡献。**

严格因果 PromptStereo 消除了上一轮最严重的未来信息问题；d6/d7 的 28% EPE、25% metric MAE 改善也是真信号。但方法仍接近经典 pose-aware depth reprojection，而跨同一数据集的 d1-d5 仅改善 1.4%，暴露了严重的 anchor-quality 和分布依赖。

所谓“超过 PPM+pose”也不能夸大：EPE 仅好约 0.4%，MAE 基本持平，DTCE反而更差。真正价值是严格因果，而非精度全面优于 PPM。

## 最大问题

1. **benchmark exploit 尚未排除。**
   方法与 SCARED GT 共用 pose、标定、静态点云假设和投影/z-buffer 算子。不是 GT 数值泄漏，但可能是 evaluator-aligned shortcut。d8/d9 使用相同标签生成，因而即便最终结果很好，也无法单独解除该质疑。
2. **算法新颖性不足。**
   Frame-0 depth、SE(3) 传播、z-buffer、当前深度补洞，本质上是经典 RGB-D/surfel mapping。必须超过同输入的经典几何基线；只超过 image-only PPM/MoCha 是不公平比较。
3. **跨序列稳健性仍弱。**
   d1-d5 ungated macro 退化，8 px gate 后仅 -1.4%，且被 d4k4 单个 outlier 控制。14/16 clip 改善不能抵消灾难性重尾。PPM anchor 的 +6% 进一步说明收益依赖首帧模型质量，而非记忆机制自身稳健。

## 访问 d8/d9 前必须完成

1. 用完整 20 帧重跑 d1-d5，不能用 5-frame cache 作为泛化证据；报告 macro、逐 clip、anchor EPE 与最终增益关系。
2. 同输入比较：previous-frame warp、frame-0 warp、rolling keyframe、简单 surfel/TSDF fusion，以及带相同 innovation reject 的版本。
3. 补 shuffled-pose 控制；已有 identity 和 pose-noise 结果保留。
4. 对 8 px gate 报 accepted/rejected coverage、两部分各自误差及阈值敏感性。阈值现在必须冻结，禁止继续按 clip 调。
5. 测本机 batch-1 端到端 p50/p95、峰值状态内存和长期流式状态是否有界。官方“实时”不能代替实际部署测量。
6. 在一种**不使用固定关键帧点云重投影生成 GT**的数据上验证，且包含独立物体或组织运动。否则只能声称 “SCARED rigid-phantom kinematic propagation”。

## 唯一最高价值下一步

做一个**独立渲染机制压力测试**：在提供真实 camera pose、但每帧深度直接渲染且含静态/非刚体区域的数据上，同时比较 Prompt、当前方法及最强经典 pose-aware fusion。

硬门槛：

- 整体 EPE 和 metric MAE 至少改善 **10%**；
- 至少 **75% sequences** 同向；
- 动态区域相对 Prompt 退化不超过 **1%**；
- 相对最强经典 pose-aware baseline 再改善至少 **3% EPE**。

过门槛后，中心贡献可表述为“面向机器人内窥镜的严格因果、标定公制运动学表面记忆”。过不了，就应降级为 SCARED 数据机制观察，不足以支撑博士中心章节或顶会主论文。

## Round 4 (2026-07-31T12:31:28+08:00)

### Assessment (Summary)

- Metric evidence: 8/10
- Doctoral contribution: 6/10
- Methodological novelty: 4/10
- Verdict: one core PhD thesis chapter; NeurIPS/ICML Weak Reject
- Key criticism: the result is strong and causal, but the central operations
  remain close to classic pose-aware depth reprojection and still lack an
  independent label pipeline and same-input classical comparisons

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## Final Round Verdict

- **Metric evidence：8/10**
- **Doctoral contribution：6/10**
- **Methodological novelty：4/10**
- **NeurIPS/ICML：4/10，Weak Reject**
- **机器人/医疗视觉 venue：完成剩余控制后可到 6/10**

**是的，这现在达到博士论文“一个核心实验章节”的质量，但还不足以作为整篇博士论文的中心算法创新。**

### Evidence

有效子集的证据已经很强：

- 18 clips 上 EPE -30.3%、Bad2 -52.4%、metric MAE -28.9%；
- EPE 17/18、Bad2 18/18、MAE 17/18 同向；
- 严格 framewise causal、零内窥镜训练、无 GT 输入；
- identity 和 reversed-pose 控制均灾难性退化；
- 合理 pose drift 保留超过 87% 增益。

这足以支持：

> 准确的机器人运动学能够把自然图像预训练的单帧公制双目预测转化为显著更稳健的内窥镜时序深度。

d4/d5 的处理也是可辩护的：外部已发表协议事先认定其标定无效，且你们仍完整披露失败。不要删除这些结果，应把它们作为“方法依赖正确标定”的 stress test。

但 DTCE 只改善 6.5%，不能声称大幅解决 temporal consistency。

### Novelty

核心操作仍是经典的 metric lifting、SE(3) reprojection、z-buffer 和 hole filling。大结果不能自动制造算法新颖性。

真正可认领的是：

- 自然预训练双目与机器人运动学的零训练组合；
- 在高光、低纹理内窥镜中，持久公制表面比逐帧重估可靠的系统性发现；
- 严格因果的 accuracy/robustness 结果。

不能认领“新型三维记忆”或“新型几何融合”，除非显著超过同输入的经典方法。

### 仍阻塞 d8/d9 的事项

在一次性 final access 前必须完成并冻结：

1. **同输入 pose-aware baselines**：previous-frame warp、frame-0 warp、rolling keyframe、简单 surfel/TSDF fusion。只比较 image-only PPM/MoCha 不足以证明贡献。
2. **独立标签管线验证**：至少一个 GT 不是由固定关键帧点云加同一 pose 重投影生成的数据；否则 d8/d9 再好也无法排除 benchmark alignment。
3. **实际流式成本**：本机 batch-1 端到端 p50/p95、峰值和长期状态内存。官方 PromptStereo “实时”不能代替本系统测量。
4. 冻结有效数据定义、算法、阈值、标定输入和失败回退；d4/d5 继续作为附录 stress test。此后不得再根据 d8/d9 改方法。

### 单一最高价值下一步

做一次**独立渲染、同输入基线的判决实验**：

在具有真实 camera pose、逐帧直接渲染 metric depth、且包含静态与独立运动区域的数据上，比较 PromptStereo、当前方法、previous-frame warp 和 surfel/TSDF。

通过门槛：

- 相对 PromptStereo，EPE 和 MAE 均改善至少 **10%**；
- 至少 **75% sequences** 同向；
- 相对最强 pose-aware classical baseline 再改善至少 **3% EPE**；
- 动态区域不比 PromptStereo 恶化超过 **1%**。

通过后冻结并一次性打开 d8/d9，博士中心章节成立。未通过则应将贡献降格为“SCARED 有效标定子集上的机器人运动学发现”，仍有价值，但不是一般内窥镜方法，也不够顶会。

</details>

### Actions Taken

- Re-ran the complete 20-frame source protocol.
- Separated the externally predetermined valid SCARED datasets1--3 from the
  known invalid-calibration datasets4/5 stress test.
- Added identity, reversed-pose, and deterministic pose-drift controls.
- Retained all negative rolling-keyframe and causal multi-anchor results.

### Results

- Official-valid datasets1--3: EPE 1.7761 to 1.2049 (-32.2%), Bad2 -50.5%,
  metric MAE -31.5%; EPE wins 10/10 clips.
- Combined datasets1--3 and datasets6/7: EPE 1.82583 to 1.27322 (-30.3%),
  Bad2 24.709% to 11.761% (-52.4%), metric MAE 1.50156 to 1.06796 mm
  (-28.9%), and DTCE 0.90877 to 0.85005 mm (-6.5%).
- Correct temporal pose correspondence reaches 1.3587 EPE on datasets6/7;
  identity and reversed pose controls fail at 3.9830 and 4.2444 EPE.
- Including invalid-calibration datasets4/5 reduces the dataset1--5 macro EPE
  gain to 4.5%, so valid calibration is an explicit method assumption.

### Status

The four-round loop is complete. The result passes the threshold for a core
doctoral thesis chapter but not for a top-venue central algorithm. Same-input
classical baselines, independent direct-rendered ground truth, and measured
streaming cost remain required before the frozen one-time dataset8/9 access.

## Method Description

Kinematic Metric Memory (KMM) combines a released natural-image-pretrained
framewise stereo network with calibrated robot motion. At the first frame,
predicted disparity is lifted through the rectified stereo projection into a
metric camera-space surface. For each later frame, robot kinematics supplies
the relative SE(3) transform; the stored surface is transformed and rendered
with visibility-aware z-buffering and a fixed local forward splat. The current
frame's independent PromptStereo prediction fills pixels not observed in the
rendered memory. The entire pipeline is causal, reads no ground truth or
evaluation mask, and uses no endoscopic training.

The mechanism tests whether metric surface persistence is more reliable than
repeated photometric matching in textureless, specular endoscopic video.
Correct pose order is essential, moderate calibration drift is tolerated, and
known invalid calibration causes failure. The current result therefore
supports a calibrated robotic-endoscopy claim, while independent directly
rendered ground truth is still required for a broader endoscopic-video claim.

## Post-Loop Supplemental Evidence

With identical PPMStereo inputs and SCARED d6/d7 geometry, fixed-anchor KMM
reaches 1.36418 EPE, compared with 1.45788 for previous-frame recursive warp,
1.60426 for a ten-frame rolling keyframe, and 1.56036 for a minimal accumulated
surfel point map. The comparison supports the empirical value of preserving a
reliable metric anchor, but not a new-representation claim.

The first independent direct-rendered static sequence is a negative
generalization result. PromptStereo reaches 0.45799 EPE and 0.61498 mm metric
MAE; direct fixed-anchor overwrite reaches 0.47501 and 0.67614, and
equal-variance observation/memory fusion reaches 0.44252 and 0.62284. This
misses the preregistered 10% EPE-and-MAE gate. A direct-rendered non-rigid
sequence remains the final mechanism test; the static result is not hidden or
counted as confirmation.

The subsequent independently rendered 5 mm non-rigid sequence is also
negative and closes the rigid-propagation branch: framewise PromptStereo
reaches 0.46167 EPE, whereas fixed-anchor propagation reaches 1.40902,
equal fusion 0.87230, previous-frame recursion 0.74827, and even a GT-depth
rigid anchor 1.35167. The deformation violates the model, so these results
cannot support general non-rigid endoscopy claims.

A same-input cross-model agreement pilot gives the best datasets6/7 EPE and
MAE so far: 1.32218 EPE, 9.43159% Bad2, 1.04874 mm MAE, and 1.03636 mm DTCE.
This is only a modest improvement over the PromptStereo fixed anchor and
slightly worsens Bad2; a three-estimate temporal median is worse at
1.32771/9.60543%/1.05174. The branch remains promising but does not change the
Round 4 doctoral-level verdict.

## Target-Development Round 2 (2026-07-31)

### Assessment (Summary)

- Doctoral chapter contribution: 7/10
- Metric evidence: 8/10
- Novelty: 5/10
- Verdict: ready as a carefully scoped doctoral chapter; almost ready for a
  top medical-imaging or robotics venue
- Main remaining blocker: one untouched, independently evaluated calibrated
  mostly-rigid robotic cohort

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## Round 2 Review

### 1. Scores And Verdict

| Dimension | Score |
|---|---:|
| Metric evidence | **8/10** |
| Doctoral chapter contribution | **7/10** |
| Novelty | **5/10** |
| Top medical/CV venue | **5/10** |

**Verdict:** **Ready** as a carefully scoped doctoral chapter; **Almost ready**
for a top medical-imaging/robotics venue; **Not ready** for a top general CV
venue.

The result is now substantially more convincing as an empirical systems
contribution. The gain is not merely against an image-only baseline:
fixed-anchor KMM beats three pose-aware alternatives under matched RRESM
inputs and geometry.

### 2. Is The Same-Input Gap Addressed?

**Yes, for empirical attribution on this development cohort.**

The comparison now fixes:

- RRESM predictions
- poses and calibration
- innovation scale
- hole fallback
- clips, frames, and evaluation
- information available at inference

KMM beats the strongest classical alternative by **8.9% EPE, 18.2% Bad2, and
8.6% metric MAE**, with all three metrics improving on **8/8 clips**. This
rules out the earlier explanation that almost any pose-aware propagation would
provide the reported gain.

However, this only **partially addresses novelty**. It establishes that
fixed-anchor memory is a materially better design choice in this setting; it
does not make lifting, SE(3) reprojection, z-buffering, or fallback novel
algorithms. The defensible novelty is the design insight and its controlled
validation, not a new general reconstruction primitive.

One fairness caveat remains: scale 0.75 was selected for KMM on this cohort and
then shared by the alternatives. If propagation methods have different
optimal scales or refresh parameters, reviewers may ask whether each received
comparable development effort. This should be disclosed, but it is no longer
the dominant blocker.

The rejected Prompt+RRESM anchor is useful negative evidence against "more
models automatically help," but should remain an ablation rather than a main
contribution.

### 3. Remaining Single Highest-Value Blocker

**An untouched, independently evaluated calibrated mostly-rigid robotic
cohort.**

Every important component and scale has now been developed or selected using
d8/d9. Consequently, the current results estimate development-cohort
performance, not generalization. The most valuable remaining experiment is to
freeze RRESM, KMM scale 0.75, anchor policy, and all fallback rules, then
evaluate once on unseen sequences, ideally with:

- a different acquisition or GT-generation pipeline;
- realistic robot-derived pose and hand-eye calibration rather than optimized
  official trajectories;
- equal-clip reporting and no threshold selection.

Without this experiment, the chapter is sound as a SCARED development study,
but a top-venue paper cannot make a robust cross-sequence, cross-system, or
practical reliability claim.

### 4. Exact Safe Claim

> On the target-developed SCARED d8/d9 development cohort, fixed-anchor
> Kinematic Metric Memory, using official camera poses and calibration,
> improved the same frozen RRESM predictions from 1.2397 to 1.0533 EPE, from
> 15.70% to 11.11% Bad2, and from 1.2301 to 1.0623 mm metric MAE. Under matched
> inputs and fallback, it outperformed the strongest tested classical
> pose-aware alternative by 8.9% EPE, 18.2% Bad2, and 8.6% metric MAE, with
> EPE, Bad2, and MAE improving on all eight clips. Its DTCE advantage over the
> best classical alternative was marginal at 0.5%. The scale and method were
> selected on this development cohort, and the evidence applies to calibrated,
> mostly rigid robotic endoscopy rather than deformable tissue or unseen
> clinical systems.

Do not call this test-set performance, zero-shot generalization, general
deformable-tissue robustness, or a 33.9% gain attributable to KMM. The
**15.0% versus frozen RRESM** and **8.9% versus matched rolling-keyframe
fusion** are now the central defensible effect sizes.

</details>

### Actions Taken

- Reproduced the frozen SAV checkpoint-soup plus RRESM WTRefine result:
  1.23967 EPE, 15.6962% Bad2, and 1.23013 mm metric MAE.
- Added strict-causal fixed-anchor KMM with a globally shared 0.75 innovation
  scale.
- Ran matched previous-frame, ten-frame rolling-keyframe, and accumulated
  surfel controls using the same RRESM predictions, poses, calibration,
  fallback, update scale, clips, and evaluation.
- Rejected the Prompt/RRESM cross-model anchor because its d9 degradation
  raised macro EPE to 1.12574.

### Results

- RRESM+KMM: 1.05334 EPE, 11.1130% Bad2, 1.06233 mm metric MAE, and
  0.74584 mm DTCE.
- Relative to frozen RRESM: -15.0% EPE, -29.2% Bad2, -13.6% metric MAE, and
  -5.1% DTCE.
- EPE, Bad2, and metric MAE improve on all eight d8/d9 clips.
- Strongest matched classical control, rolling keyframe: 1.15585 EPE,
  13.5781% Bad2, and 1.16191 mm metric MAE.
- Relative to rolling keyframe: -8.9% EPE, -18.2% Bad2, and -8.6% metric MAE.

### Status

The target-development review loop is complete. The method is frozen for an
independent-cohort evaluation.

## Deployment Incremental Review (2026-07-31)

- Doctoral chapter contribution: **7.5/10**, ready with scoped claims.
- Practical value: **6/10**; novelty remains **5/10**.
- KMM module throughput is supported at 20.80--26.46 FPS (22.65 FPS macro)
  for native 1280x1024 disparity maps with precomputed disparities and poses.
- The 1.0533-EPE high-accuracy pipeline is not established as real-time.
  PromptStereo was measured at approximately 0.40 s/frame; per-frame RRESM
  latency was not measured in this increment and must not be conflated with
  the PromptStereo measurement.
- Anchor-hold is a separate 1.3425-EPE/18.52-FPS operating point measured
  after initialization under four-GPU concurrent execution, not an
  end-to-end clinical latency claim.
- Highest-value remaining experiment: frozen single-GPU refresh-interval
  Pareto at `N={1,5,10,infinity}`, reporting EPE/Bad2/MAE, FPS, p50/p95
  latency, and first-frame delay on an unselected calibrated cohort.

## Source-Protocol Refresh Review (2026-07-31)

### Assessment (Summary)

- Doctoral chapter contribution: **7/10**
- Novelty: **5/10**
- Practical value: **5/10**
- Verdict: **Almost**
- This is a cross-development-subset replication, not a held-out test,
  because datasets6/7 were involved in earlier exploration.

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 严格增量复核

### 1. 评分

| 维度 | 评分 | 判断 |
|---|---:|---|
| 博士章节 | **7/10** | 扎实的开发集系统证据，但尚无真正确认性评估 |
| Novelty | **5/10** | 固定锚点和稀疏刷新具有实证价值，核心几何仍是经典组件 |
| 实用价值 | **5/10** | 有明确效率潜力，但 10.85 FPS、official poses 和 20 帧验证不足以证明实际实时部署 |

**Verdict：Almost。**

作为明确标注 development study 的博士章节已经接近完成；作为“实时、可部署、可泛化”的医学影像贡献仍未 ready。

### 2. d8/d9 Leakage 是否已解决

**只部分解决，没有实质解决无偏评估问题。**

正面之处是：

- 本实验没有读取 d8/d9；
- 没有复用 d8/d9 选择出的 `alpha=0.75`；
- `alpha=1.0` 下在另一组 SCARED clips 仍出现大幅改善，说明现象并不依赖该特定 alpha。

但这不能恢复一个 held-out test：

- d6/d7 已用于历史方法探索和选择；
- d8/d9 已在此前开发中被查看；
- 当前 KMM、刷新策略及实验问题本身是在了解既往结果后形成的。

因此，这是一项有价值的**跨开发子集复现**，不是 source-only confirmatory test。尤其不能称整个系统为 source-only：网络权重没有 SCARED fine-tuning，但算法和协议使用了 SCARED d6/d7 进行选择。

### 3. 10.85 FPS 能否称为实时

**不能。**

10.85 FPS 是下列条件下的计算值：

- A100；
- 本地输入；
- 20 帧窗口；
- 一次 PromptStereo 加 20 次 KMM 的串行时间摊销；
- 不含完整采集、pose ingestion、预处理、调度、显示或网络存储。

公式本身成立，而且略保守，因为首帧是否还需要一次 KMM 可进一步澄清。但它只能称为：

> 20-frame amortized local-compute throughput of 10.85 FPS on an A100.

10.85 FPS 低于常见 25/30 FPS 视频率，也没有预先声明的临床延迟标准。SMB 的 0.26 FPS 可以作为存储路径瓶颈披露，但既不能用于否定算法速度，也不能被隐藏后把本地计算速度称为端到端速度。

### 4. Exact Defensible Claim

> Using a natural-image-pretrained PromptStereo model without SCARED weight fine-tuning, we selected and evaluated a fixed-anchor KMM protocol on the SCARED d6/d7 development cohort. Over the first 20 frames of eight clips, the single-observation `N=∞` configuration reduced equal-clip macro EPE from 1.8879 to 1.3748, Bad2 from 21.16% to 9.44%, metric MAE from 1.4580 to 1.0973 mm, and DTCE from 1.1565 to 1.0551 mm. It was only 1.25% worse in EPE than refreshing PromptStereo every frame, while improving Bad2 and MAE on all eight clips and EPE on seven. With local inputs on an A100, one PromptStereo observation amortized over 20 KMM updates yielded a calculated compute throughput of 10.85 FPS. These are development-cohort and local-compute results, not held-out generalization or end-to-end real-time performance. The method assumes available accurate camera pose and calibrated, mostly rigid robotic scenes.

不要使用：

- “source-only system”
- “held-out d6/d7 evaluation”
- “real-time at 10.85 FPS”
- “one observation is sufficient for a sequence”
- “robust to tissue deformation”
- “deployable from robot kinematics”而未验证真实编码器和手眼标定输入

### 5. Top 3 Blockers And Minimum Fixes

1. **没有未见确认集。**
   最小修复：冻结全部代码、alpha、刷新规则和指标后，在此前从未检查的新采集或外部 calibrated robotic cohort 上一次性评估。不能重新把 d8/d9 包装成 held-out。

2. **20 帧不足以验证 fixed-anchor memory。**
   最小修复：在完整 clips 或至少数百连续帧上报告 EPE/Bad2/MAE 随 anchor age 的曲线、可见覆盖率和失败率。当前结果只证明短时传播，不能证明长期锚点保持。

3. **official poses 与端到端速度缺少部署真实性。**
   最小修复：在单 GPU、无并发的顺序 pipeline 中使用真实机器人 pose/手眼标定输入，报告 p50/p95 latency、实际 FPS 和姿态误差敏感性。必须同时计入神经观测、pose 获取、KMM 和输出。

最重要的剩余实验仍是**冻结协议后的真正未见 cohort 评估**；长时序和真实端到端计时决定实用价值，但不能替代独立性证据。

</details>

### Actions Taken

- Rebuilt PromptStereo Unlimited-576 predictions for all eight datasets6/7
  clips without accessing datasets8/9.
- Kept the natural-image-pretrained weights frozen and used the predeclared
  full geometric update (`alpha=1.0`), not the datasets8/9-selected 0.75.
- Evaluated neural-observation refresh intervals `N={1,5,10,infinity}` with
  the same anchor, poses, calibration, and 20-frame protocol.
- Repeated single-GPU timing with local inputs to separate compute from SMB
  storage throughput.

### Results

| Mode | EPE | Bad2 | MAE (mm) | DTCE (mm) |
|---|---:|---:|---:|---:|
| PromptStereo framewise | 1.88794 | 21.1581% | 1.45797 | 1.15653 |
| KMM, `N=1` | 1.35783 | 9.3981% | 1.08660 | 1.05324 |
| KMM, `N=5` | 1.35801 | 9.3999% | 1.08798 | 1.05354 |
| KMM, `N=10` | 1.36297 | 9.4219% | 1.09110 | 1.05404 |
| KMM, `N=infinity` | **1.37482** | **9.4428%** | **1.09725** | **1.05509** |

The `N=infinity` mode improves EPE by 27.18%, Bad2 by 55.37%, metric MAE
by 24.74%, and DTCE by 8.77% relative to framewise PromptStereo. It is only
1.25% worse in EPE than `N=1`; Bad2 and MAE improve on all eight clips and
EPE improves on seven.

With local inputs on one A100, PromptStereo runs at 2.20 FPS and KMM at
14.40 FPS. One neural observation amortized over the 20-frame protocol gives
a calculated local-compute throughput of 10.85 FPS. Direct SMB-backed
PromptStereo input reaches only 0.26 FPS and is reported separately as an I/O
path result.

### Status

The refresh review is complete at the skill's positive stop condition
(`score >= 6` and verdict `Almost`). Claims remain scoped to a short-horizon
SCARED development study with official poses and calibration.

## Long-Horizon Incremental Review (2026-07-31)

### Assessment (Summary)

- Doctoral chapter contribution: **7.5/10**
- Novelty: **5/10**
- Practical value: **4.5/10**
- Verdict: **Almost**
- The 8,713-frame experiment resolves the short-horizon evidence gap, but
  demonstrates degradation rather than long-term stability.

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 更新评分与 Verdict

| 维度 | 评分 | 变化 |
|---|---:|---|
| 博士章节 | **7.5/10** | 长序列压力测试显著增强实验完整性和可信度 |
| Novelty | **5/10** | 不变；负结果丰富机制分析，但没有形成新算法 |
| Practical value | **4.5/10** | 略降；长时退化和失败的固定周期刷新暴露了实际限制 |

**Verdict：Almost。**

作为诚实报告适用范围、长期退化和负结果的博士章节已经很接近完成；作为长期可靠或可部署的 metric stereo 方法仍然不 ready。

### 是否解决了 20 帧证据问题

**是，短时证据不足已经充分解决。**

8713 个连续帧、逐帧传播、按真实 frame index 分桶，足以证明方法在远超 20 帧的范围内确实持续运行。相对不做 pose propagation 的 hold control，固定锚点 KMM 的巨大优势也证明长期结果不是简单保持首帧 disparity。

但新实验并没有证明“长期稳定”，反而明确发现：

- EPE 从 `0-99` 的 1.92 增至 `1000+` 的 7.68；
- 全序列宏 EPE 为 4.68，已明显偏离初始高精度工作点；
- 每 100 帧无条件刷新进一步恶化至 6.17 EPE。

因此安全结论是：

> Kinematic propagation remains substantially better than holding the initial disparity without pose compensation over long sequences, but fixed-anchor accuracy degrades with temporal distance and naive periodic refresh does not prevent this degradation.

不能声称长期无漂移、单锚点足够覆盖完整手术，或每 100 帧刷新失败已经证明唯一原因是 memory contamination。

### 对“坏观测污染 Memory”的判断

这是**有证据支持的解释，但尚未被因果证明**。后期 raw PromptStereo 本身从 1.05 恶化到约 5.03 EPE，确实解释了为什么盲目写入可能有害。

但是 anchor age 与场景时间位置完全相关：后期画面本身更难。当前结果无法区分：

- 几何传播误差随 anchor age 累积；
- 新表面和遮挡区域增加；
- 后半段图像本来更困难；
- 刷新操作本身改变覆盖或融合状态。

论文应写“consistent with corruption by inaccurate later observations”，不能写“demonstrates that observation corruption is the cause”。

### 最小下一步

做一个**matched-target multi-origin anchor experiment**，无需设计新方法：

- 在每段序列的多个时间点初始化 anchor；
- 对固定的 `25/100/250/500` 帧 horizon 传播；
- 在完全相同的 target frames 上比较 fresh-anchor KMM、frame-0 KMM、raw Prompt 和 no-pose hold；
- 按 anchor age 和绝对 frame position 双因素报告。

这是当前最小且最关键的实验，因为它能把真正的 anchor-age 退化与后期场景难度分离，并判断周期刷新失败究竟来自坏观测还是传播机制。完成后仍需一个从未参与历史探索的 cohort，才能获得无偏确认性证据。

</details>

### Actions Taken

- Propagated the frozen frame-0 PromptStereo anchor through all 8,713
  datasets6/7 frames and evaluated every 25th target by its true frame index.
- Added the matched unwarped frame-0 hold control.
- Generated 90 PromptStereo observations at 100-frame intervals and tested a
  periodic rolling-anchor KMM without selecting the interval on results.

### Results

- Fixed frame-0 KMM: 4.67820 EPE, 25.6264% Bad2, 3.07568 mm MAE.
- Unwarped frame-0 hold: 26.66565 EPE, 92.4689% Bad2, 23.76071 mm MAE.
- Raw PromptStereo at 100-frame samples: 4.01762 EPE, 49.6051% Bad2,
  3.34402 mm MAE.
- Rolling KMM with 100-frame refresh: 6.16751 EPE, 53.0793% Bad2,
  4.69187 mm MAE; rejected.
- Fixed-anchor EPE by age: 1.9159 (0--99), 3.0711 (100--249), 4.2500
  (250--499), 4.9237 (500--999), and 7.6818 (1000+).

### Status

The long-horizon evidence gap is closed. The next mechanism experiment must
separate anchor age from absolute scene time using matched targets and
multiple anchor origins.

## Strict Doctoral Review Loop, Round 1 (2026-07-31)

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. Scores

- Doctoral contribution: **6/10**
- Novelty: **4/10**
- Empirical rigor: **6/10**
- Practical value: **4/10**

The work supports a substantial thesis chapter on calibrated, mostly rigid SCARED sequences. It does not yet support an 8/10 doctoral centerpiece. The strong development gains do not compensate for conventional core operations, the absence of unbiased positive confirmation, long-horizon failure, or the lack of a real robot-to-output deployment test.

## 2. Verdict

**NOT READY**

## 3. Fatal Weaknesses Ranked, With Minimum Feasible Fixes

1. **There is no unbiased positive generalization result.** Every positive SCARED cohort has development exposure: d8/d9 were target-developed, d6/d7 were historically explored, and d1-d3 provide valid-calibration development evidence. d4/d5 cannot repair this because their calibration is invalid. The independent directly rendered static experiment misses its EPE-and-MAE gate, and the non-rigid experiment is decisively negative. Thus all large positive effects remain compatible with SCARED-specific evaluator alignment or scene structure.

   **Minimum fix:** freeze the complete method before obtaining a genuinely unseen calibrated robotic cohort with independently generated metric depth. Use at least eight independently acquired sequences from at least two procedures or acquisition sessions, equal-sequence aggregation, and no threshold, scale, refresh, mask, or fallback changes after labels are opened. SceneFlow or another renderer can strengthen mechanism evidence but cannot substitute for this clinical-domain confirmation.

2. **The central method is not sufficiently original for an 8/10 doctoral contribution.** Metric lifting, SE(3) reprojection, z-buffering, fixed-keyframe persistence, and hole fallback are classical mapping operations. The matched previous-frame, rolling-keyframe, and minimal surfel controls establish that the chosen fixed-anchor recipe is empirically better on SCARED development data; they do not establish a new estimator or representation. The 0.75 scale was selected for KMM on d8/d9, further limiting the methodological meaning of those comparisons.

   **Minimum fix:** the thesis needs one original, falsifiable mechanism beyond fixed-anchor reprojection. The most defensible candidate is a label-free reliability-aware anchor acceptance/update rule derived from the anchor-age experiment. Develop it only on valid d1-d3, freeze all choices, use d6/d7 as cross-development replication, and then test it once on the unseen cohort. Compare against independently developed previous-frame, fixed-anchor, periodic refresh, uncertainty-weighted surfel/TSDF, and oracle-refresh upper bounds. A different small gate with no causal evidence is not sufficient.

3. **The method fails as long-horizon video memory.** Fixed-anchor EPE rises from 1.92 at ages 0-99 to 7.68 beyond 1,000 frames. Blind 100-frame refresh is worse than the fixed anchor. The current evidence therefore supports short-horizon persistence, not reliable sequence-level memory. A system that is accurate for 20 frames but degrades strongly with age is not yet a practical surgical-video solution.

   **Minimum fix:** complete the matched-target multi-origin experiment below, then implement at most one preregistered label-free refresh/rollback policy if the diagnostic identifies a usable reliability signal. Require it to beat both fixed-anchor and periodic-refresh baselines on EPE and metric MAE without worsening Bad2 or DTCE, with the same direction on at least 75% of valid-calibration clips.

4. **The causal statement that later observations “corrupt memory” is premature.** Anchor age, absolute sequence time, visibility loss, new surfaces, and frame difficulty are confounded. Later PromptStereo observations are worse, and rolling refresh is worse, but these facts do not prove that observation error rather than propagation age, coverage, or scene change causes the failure. `CLAIMS_FROM_RESULTS.md` currently states the causal conclusion more strongly than the evidence permits.

   **Minimum fix:** run the matched-target protocol and restrict the interim conclusion to “consistent with inaccurate refresh observations” until same-target contrasts separate age from origin quality and absolute frame position.

5. **Practical robot deployment is not evaluated.** The code consumes official SCARED `camera-pose` matrices directly. It does not validate encoder kinematics, hand-eye calibration, timestamp synchronization, or online pose ingestion. Reported KMM FPS excludes the expensive high-accuracy neural pipeline; the high-accuracy backbone is approximately 2.2-2.5 FPS. Aggregate module FPS is not p50/p95 end-to-end latency.

   **Minimum fix:** run a single-stream, single-GPU sequential benchmark using actual robot-derived poses and measured hand-eye calibration. Include acquisition/read, rectification, neural observation, pose ingestion, KMM, transfer, and output. Report first-frame delay, steady-state p50/p95, FPS, peak VRAM, and calibration perturbation sensitivity. Otherwise delete “real-time” and “robot-kinematics deployment” claims.

6. **The renderer/evaluator does not expose enough attribution.** Propagation coverage is printed but not stored in evaluation summaries; errors are not split between propagated and fallback pixels. The evaluation mask also depends on prediction positivity and finiteness without reporting target-valid coverage. These omissions matter because decreasing splat coverage and stale fallback could explain age-dependent behavior.

   **Minimum fix:** report target-valid prediction coverage, z-buffer coverage, propagated-region metrics, fallback-region metrics, and disocclusion/new-surface metrics for every age bin. Use a fixed GT-valid denominator and count invalid predictions as failures or disclose them separately. This is a small code and analysis change.

7. **General deformable endoscopy is explicitly falsified.** On the independently rendered 5 mm non-rigid sequence, fixed-anchor KMM reaches 1.409 EPE versus 0.462 for framewise PromptStereo; even a GT-depth rigid anchor fails. This is a model-assumption failure, not a minor domain shift.

   **Minimum fix:** either scope the entire contribution to calibrated, mostly rigid robotic scenes, or introduce and independently validate a deformation detector/fallback. No general non-rigid, tissue-motion, or clinical-scene claim is admissible from the current evidence.

## 4. Highest-Value Next Action

**Yes. The matched-target multi-origin anchor experiment is the highest-value experiment immediately executable with current d1-d7 data and four A100s.** It is not the experiment most likely to close the defense bar; only a genuinely unseen independently labelled cohort can do that. Its value is that it determines what method should be built before spending that cohort.

## 5. Exact Matched-Target Multi-Origin Protocol

Use only valid-calibration d1-d3 and d6-d7. Exclude d4/d5 and never access d8/d9. Freeze natural-image PromptStereo weights, input resolution, iterations, `alpha=1.0`, pose convention, splat/z-buffer implementation, fallback, metrics, and target schedule before evaluation.

For every full sequence, define target frames solely from sequence length: all `t = 500 + 25k` with `t < sequence_length`. For each target, use horizons `h={25,100,250,500}` and origins `o=t-h`. Generate one frozen PromptStereo prediction at every required origin and target.

For every `(o,t)` pair evaluate:

1. Fresh-origin KMM propagated from `o` to `t`, using only the origin prediction and the existing stale-anchor fallback.
2. Frame-0 KMM evaluated on the identical target `t`.
3. Raw PromptStereo at target `t`.
4. Unwarped no-pose hold of the same origin prediction.
5. The strongest frozen same-input pose-aware baseline.

Commit all predictions before reading target GT. GT may be used only for terminal evaluation and explanatory analysis, never to select origins, horizons, thresholds, or a gate.

Report equal-clip EPE, Bad2, metric MAE, target-valid coverage, z-buffer coverage, and propagated/fallback-region errors. Primary inference is the within-target contrast among the four anchor ages, with sequence-cluster bootstrap intervals. Also report downstream error against origin PromptStereo error and absolute target position using a preregistered mixed model. This separates target difficulty from anchor age and quantifies whether poor later anchors, propagation duration, or both explain rolling-refresh failure.

Do not call a post-hoc GT correlation a deployable reliability rule. It may motivate one subsequent source-developed, label-free rule.

## 6. Exact Pass Condition for Round 2

Round 2 passes only if **all** of the following hold:

1. Doctoral contribution is rescored at **8/10 or higher**, the explicit verdict is **READY**, and no fatal methodological issue remains.
2. The matched-target experiment is complete on all feasible valid d1-d3/d6-d7 clips, with coverage-split metrics and sequence-level uncertainty, and the causal account of anchor-age degradation is corrected accordingly.
3. A single preregistered label-free reliability-aware memory policy beats fixed-anchor, periodic-refresh, and the strongest same-input classical baseline on both EPE and metric MAE, does not worsen Bad2 or DTCE by more than 1% relative, and improves at least 75% of clips.
4. On a genuinely unseen independently labelled calibrated robotic cohort, the completely frozen method improves EPE and metric MAE by at least 10% over framewise PromptStereo, improves EPE by at least 3% over the strongest same-input pose-aware baseline, improves at least 75% of sequences, and has a sequence-cluster 95% interval excluding zero.
5. If a real-time claim remains, the full sequential pipeline achieves at least 25 FPS with p95 latency at most 40 ms on the declared deployment hardware after initialization. Otherwise the real-time claim is removed.
6. Non-rigid performance is either supported by an independently evaluated deformation-aware fallback with no more than 1% degradation versus framewise PromptStereo in moving regions, or every general non-rigid claim is removed.

The matched-target experiment alone cannot satisfy this pass condition.

</details>

### Actions Taken

- Kept datasets8/9 closed and excluded datasets4/5 because their processed
  calibration is invalid.
- Generated frozen natural-image PromptStereo observations every 25 frames
  for every feasible sequence longer than 500 frames in datasets1--3 and
  datasets6--7: 13 sequences in total.
- Evaluated every `t = 500 + 25k` target with matched origins at
  `h={25,100,250,500}`.
- Added fixed-target prediction coverage, z-buffer coverage, and separate
  propagated/fallback-region metrics.
- Tested exactly one zero-training anchor acceptance policy: accept a later
  anchor only when its median grayscale 5x5 ZNCC cost is lower than the
  frame-0 anchor cost. The window and statistic came from the existing
  photometric selector; no threshold was tuned.

### Results

At the shared targets, equal-clip macro results over all 13 valid-calibration
sequences are:

| Method | EPE | Bad2 | MAE (mm) |
|---|---:|---:|---:|
| Raw target PromptStereo | 9.69670 | 49.9188% | 6.15998 |
| Fixed frame-0 KMM, stale fallback | 8.45334 | 28.5930% | 3.48668 |
| Fixed frame-0 KMM, current fallback | **7.60255** | **27.4678%** | **3.03156** |
| Fresh 100-frame-origin KMM, current fallback | 9.86920 | 49.8198% | 6.17451 |
| Frozen ZNCC anchor policy at 100 frames | 7.63003 | 28.0344% | 3.05310 |

Fixed memory with current-observation hole filling improves raw PromptStereo
by 21.60% EPE, 44.98% Bad2, and 50.79% metric MAE. It improves EPE and MAE
on 10/13 sequences and Bad2 on 12/13. The sequence-cluster 95% intervals for
absolute improvement are `[-5.878, 0.445]` EPE, `[-31.763, -12.134]`
percentage points Bad2, and `[-8.637, -0.037]` mm MAE; EPE therefore remains
descriptively strong but not independently significant at the sequence level.

The matched-origin attribution is decisive about the failed rolling update.
As origin-target horizon grows from 25 to 500 frames, fresh-anchor z-buffer
coverage changes from 88.43% to 62.86%. Error inside the propagated region
falls from 10.36 to 3.96 EPE, while stale-origin fallback error rises from
17.74 to 35.03 EPE. Replacing stale fallback with the current target
observation substantially helps, but fresh-origin results still do not beat
the frame-0 memory. This is consistent with poor later observations and
fallback contamination, not a pure accumulation-of-pose-error explanation.

The ZNCC acceptance rule is rejected. On its d1--d3 development cohort at
the 100-frame horizon, it worsens fixed-current EPE by 0.0443, Bad2 by
0.5188 percentage points, and MAE by 0.0307 mm. No alternative window,
threshold, or post-hoc gate was tried. The result therefore closes this
simple photometric refresh direction rather than promoting it.

### Round 1 Status

The matched-target and coverage-attribution requirements are complete.
The central label-free refresh mechanism failed its source-development gate,
and no genuinely unseen calibrated robotic cohort or full 25 FPS streaming
pipeline is available. The strict doctoral pass condition is therefore not
met before Round 2 review.

## Strict Doctoral Review Loop, Round 2 (2026-07-31)

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. Scores

- Doctoral contribution: **6/10**
- Novelty: **4/10**
- Empirical rigor: **7/10**
- Practical value: **4/10**

The matched-target experiment materially improves rigor and corrects an important causal ambiguity. It does not add an original successful mechanism, unbiased confirmation, or practical real-time deployment.

## 2. Verdict

**NOT READY**

## 3. What Was Fixed

1. The evaluation now uses deterministic, exactly matched targets over 13 feasible valid-calibration d1-d3/d6-d7 sequences. d4/d5 are correctly excluded and d8/d9 remain closed.
2. Target difficulty is better controlled than in the original age-bin analysis.
3. The late-sequence effect is real and useful: fixed frame-0 memory plus current-frame hole filling improves raw PromptStereo by 21.6% EPE, 45.0% Bad2, and 50.8% metric MAE.
4. Directionality is reasonably broad: 10/13 sequences improve EPE and MAE and 12/13 improve Bad2.
5. Sequence-cluster intervals exclude zero for Bad2 and MAE. The EPE interval correctly remains reported as crossing zero.
6. The causal language is now appropriately limited to results “consistent with” poor later observations and fallback contamination.
7. The single frozen ZNCC-w5 policy was tested only on d1-d3, failed all three metrics, and was closed without rescue tuning. This is correct scientific conduct.

## 4. What Was Not Fixed

1. None of the 13 sequences is confirmatory. They all remain development-exposed SCARED data.
2. The only attempted label-free refresh mechanism failed. Fixed-anchor reprojection remains the entire positive method.
3. The winning mode uses a fresh PromptStereo prediction at every target for hole filling. It is not the sparse-observation or real-time operating point.
4. EPE uncertainty remains inconclusive, and three sequences have clinically concerning EPE/MAE regressions.
5. The matched-target implementation does not include the requested strongest same-input pose-aware baseline.
6. Coverage attribution is incomplete. The code reports propagated and fallback metrics for stale fresh-origin output, but not corresponding region metrics for fixed-current or fresh-current output.
7. Propagated-region masks change substantially across horizons. Comparing 10.36 EPE at 88.4% coverage with 3.96 EPE at 62.9% coverage is not a same-support age comparison; easier surviving pixels can explain the apparent improvement.
8. The preregistered mixed analysis separating horizon, origin quality, and absolute position is not reported. Exact target matching removes target variation, but horizon and origin time/quality remain coupled.
9. Real robot kinematics, hand-eye calibration, synchronization, single-GPU p50/p95 latency, and non-rigid robustness remain absent.

## 5. Ranked Fatal Weaknesses And Minimum Fixes

1. **No unbiased positive confirmation.** Bad2 and MAE significance on development-exposed SCARED clips cannot establish generalization. The independent static and non-rigid rendered tests remain negative.

   **Minimum fix:** evaluate the fully frozen method once on at least eight genuinely unseen calibrated robotic sequences from at least two independent acquisitions, using metric GT generated independently of SCARED poses and keyframe reprojection.

2. **No doctoral-level original mechanism survives.** The ZNCC refresh policy failed, while fixed-anchor lifting, SE(3) projection, z-buffering, and current-frame hole filling are classical operations. More evaluation of the same recipe cannot raise novelty from 4/10 to 8/10.

   **Minimum fix:** introduce one independently motivated, label-free reliability or probabilistic memory-update mechanism with a causal hypothesis. Develop it on d1-d3 only, freeze it, replicate on d6/d7, and confirm it on the unseen cohort. Do not conduct another sequence of selector or threshold rescues.

3. **The long-horizon result is not operationally safe.** Fixed-current KMM regresses EPE and MAE on 3/13 sequences, including large failures, and its EPE interval crosses zero. No deployable failure detector identifies these cases.

   **Minimum fix:** the final method must beat raw PromptStereo and the strongest pose-aware baseline on EPE and MAE in at least 75% of sequences, have dataset-cluster uncertainty excluding zero, and expose a label-free reject/fallback for harmful memory.

4. **The “practical sparse memory” and accuracy result are different systems.** The 7.6026-EPE result still runs PromptStereo at every target. At approximately 2.2 FPS, it does not address real-time surgery. The one-observation mode has different accuracy and fallback behavior.

   **Minimum fix:** report a locked accuracy/latency Pareto under one sequential implementation. If real-time remains claimed, the actual deployed operating point, including neural refreshes, must meet the declared acquisition rate.

5. **Long-horizon causal attribution remains incomplete.** Changing horizon also changes anchor origin and z-buffer support. The falling propagated-region error is especially vulnerable to coverage-selection bias.

   **Minimum fix:** recompute all horizon contrasts on the intersection of valid propagated support across horizons for each target, separately report pixels lost from support, and fit the preregistered model using origin self-error, horizon, coverage, and dataset/clip effects. This is analysis, not a new method.

6. **The strongest long-horizon classical comparison is missing.** Twenty-frame previous-frame and minimal surfel controls do not establish superiority at the late targets where the new headline is measured.

   **Minimum fix:** on the identical target/origin manifest and neural-input budget, compare fixed-current KMM against previous-frame recursion, periodic rolling anchors, and a properly implemented uncertainty-weighted surfel or TSDF baseline. Select any baseline parameters on d1-d3 and freeze them for d6/d7.

7. **Statistical independence is overstated.** Thirteen keyframe sequences come from only four SCARED datasets and fewer independent acquisitions. A clip-cluster bootstrap does not model dataset-level correlation.

   **Minimum fix:** add dataset-then-clip hierarchical bootstrap and leave-one-dataset-out sensitivity. Treat these as development uncertainty, not population-level confidence.

8. **Robot and tissue applicability remain unvalidated.** Official camera poses bypass encoder kinematics, calibration drift, and synchronization. The independent non-rigid test strongly rejects rigid propagation.

   **Minimum fix:** use real encoder plus hand-eye inputs for the practical claim, and either implement a validated deformation fallback or scope every claim to mostly rigid calibrated scenes.

## 6. Highest-Value Next Action Executable Now

The highest-value action with existing data is **not another photometric gate**. It is a locked long-horizon adjudication combining common-support attribution and strong same-input classical baselines.

Use the existing 13-sequence target manifest. Compare fixed-current KMM, raw PromptStereo, previous-frame recursion, rolling anchors at the already declared horizons, and uncertainty-weighted surfel/TSDF. Give every method identical current PromptStereo fallback and pose information. Freeze baseline parameters on d1-d3 and report d6/d7 separately. Recompute horizon effects on both full output and the intersection-of-coverage mask, with dataset-then-clip uncertainty.

This can establish whether fixed persistent geometry is genuinely the best classical design under late-sequence conditions. It cannot by itself satisfy the doctoral pass bar. A genuinely unseen cohort remains the highest-value action overall.

## 7. Exact Round 3 Pass Condition

Round 3 passes only if all conditions hold:

1. Doctoral contribution is **at least 8/10**, the verdict is explicitly **READY**, and no fatal issue remains.
2. A nontrivial original label-free memory mechanism survives d1-d3 development and frozen d6/d7 replication, improving fixed-current KMM by at least 10% in EPE and metric MAE, not worsening Bad2 or DTCE by more than 1%, and improving at least 10/13 sequences.
3. Dataset-then-clip uncertainty excludes zero for EPE, Bad2, and metric MAE, and the result remains positive under leave-one-dataset-out analysis.
4. The method beats the strongest matched long-horizon pose-aware classical baseline by at least 3% EPE and improves metric MAE without a Bad2 regression.
5. On a genuinely unseen independently labelled robotic cohort, the frozen method improves EPE and metric MAE by at least 10% over framewise PromptStereo, improves EPE by at least 3% over the strongest pose-aware baseline, improves at least 75% of sequences, and has sequence-cluster intervals excluding zero.
6. If real-time is claimed, the complete single-stream pipeline achieves at least 25 FPS and p95 latency at most 40 ms using real pose and calibration inputs. Otherwise the real-time claim is removed.
7. General non-rigid claims are removed unless an independently tested deformation-aware fallback limits moving-region degradation to at most 1% versus framewise PromptStereo.

The current matched-target result satisfies none of conditions 1, 2, 5, or 6 and only partially addresses conditions 3 and 4.

</details>

### Round 2 Status

The reviewer raised empirical rigor from 6/10 to 7/10 but retained the
6/10 doctoral score and `NOT READY` verdict. Round 3 will address only the
executable adjudication gaps: common-support attribution, matched long-horizon
classical baselines, and dataset-level sensitivity. These cannot substitute
for the still-missing independent calibrated cohort or a successful original
memory mechanism.

### Actions Taken for Round 3

- Reused PromptStereo's native learned confidence branch as the single
  non-photometric anchor-quality attempt. The rule was frozen before reading
  labels: accept a later anchor only if its spatial mean native confidence
  exceeds the frame-0 confidence.
- Computed a dataset-then-clip hierarchical bootstrap and leave-one-dataset-out
  sensitivity over datasets2/3/6/7.
- Re-rendered every matched target and restricted all anchor comparisons to
  the intersection of frame-0 and 25/100/250/500-frame z-buffer support.
- Treated the 25-frame fresh anchor as the matched previous-frame baseline and
  the 100/250/500-frame fresh anchors as matched rolling-anchor controls, all
  with identical current PromptStereo hole filling.
- Computed the GT multi-origin oracle only as a diagnostic upper bound.

### Round 3 Evidence

The native PromptStereo confidence policy fails its d1--d3 development gate.
At the 100-frame horizon it changes fixed-current KMM by **+2.06% EPE**,
**+23.72% Bad2**, and **+5.60% metric MAE**. The rule is closed without
testing another statistic, threshold, or reversed direction. Across all
13 sequences it reaches 7.86574 EPE, 32.4808% Bad2, and 3.22288 mm MAE,
worse than the 7.60255/27.4678%/3.03156 fixed-current result.

Dataset-then-clip inference preserves the previous conclusion. The
equal-dataset fixed-current minus raw deltas are -1.7776 EPE
(`95% CI [-6.1654, 0.4032]`), -20.3191 Bad2 percentage points
(`[-31.9746, -7.2670]`), and -2.6434 mm MAE
(`[-9.0133, -0.1356]`). All leave-one-dataset-out deltas remain negative,
although EPE still does not exclude zero.

The common support is 35.55% of GT-valid target pixels after intersecting all
five z-buffer visibility masks. On this identical support:

| Method | EPE | Bad2 | MAE (mm) |
|---|---:|---:|---:|
| Raw target PromptStereo | 4.12659 | 47.3271% | 4.84871 |
| Fixed frame-0, current fallback | **2.01369** | **22.4716%** | **1.97639** |
| Single-hop 25-frame origin | 4.19882 | 48.1977% | 4.77349 |
| Single-hop 100-frame origin | 4.16906 | 46.8534% | 4.73840 |
| Single-hop 250-frame origin | 3.28267 | 42.9908% | 3.47008 |
| Single-hop 500-frame origin | 3.09787 | 41.8199% | 3.19777 |

Thus the fixed reliable anchor remains best after eliminating support-selection
bias and under matched current-observation fallback. The GT multi-origin
oracle is 6.73698 EPE on full outputs versus 7.60255 for fixed-current KMM,
an 11.39% upper bound. It shows limited aggregate refresh headroom but is not
a deployable method.

### Round 3 Pre-review Status

The common-support, matched single-hop, hierarchical uncertainty,
and internal-confidence adjudications are complete. The attempted original
reliability mechanism failed, no independent calibrated cohort exists, and
the strict doctoral pass condition remains unmet before review.

## Strict Doctoral Review Loop, Round 3 (2026-07-31)

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. Scores

- Doctoral contribution: **6/10**
- Novelty: **4/10**
- Empirical rigor: **7/10**
- Practical value: **4/10**

Empirical attribution is stronger, but the added work is analysis and negative mechanism evidence. It does not create the original, transferable, deployable contribution required for an 8/10 doctoral score.

## 2. Verdict

**NOT READY**

## 3. What Is Fixed

1. Dataset-then-clip bootstrap and leave-one-dataset-out sensitivity now address the earlier clip-independence criticism. Bad2 and MAE remain directionally convincing; every LODO delta is favorable.
2. Common-support evaluation verifies that fixed frame-0 geometry remains best on pixels visible from all five anchors. The reported aggregate table is reproducible.
3. Support-selection bias is now exposed rather than hidden: the five-way intersection contains only 35.55% of GT-valid pixels under equal-clip averaging.
4. PromptStereo native confidence was preregistered, failed all metrics on d1-d3, and was correctly closed without reversing the rule or tuning a threshold.
5. The GT multi-origin oracle is appropriately labelled diagnostic. Its 11.39% EPE headroom quantifies how little room remains for anchor selection.
6. d8/d9 remain closed, d4/d5 remain excluded for invalid calibration, and the claims remain restricted to development evidence.

## 4. What Is Still Unfixed

1. There is still no genuinely unseen positive calibrated robotic cohort.
2. Both attempted label-free refresh rules failed. No original memory mechanism survives.
3. EPE uncertainty still crosses zero under dataset-then-clip resampling.
4. The “previous-frame” and “rolling” controls are misnamed. A prediction from `t-25` directly warped to `t` is not previous-frame recursive propagation. Origins fixed at ages 100/250/500 are not periodic rolling-keyframe policies.
5. No uncertainty-weighted surfel or TSDF control was added.
6. The common-support result is highly conditional. Only 220/358 target rows have nonzero five-way support; several clips have zero support on most targets. It cannot be presented as full-sequence performance.
7. The requested mixed analysis of horizon, origin self-error, coverage, and absolute position is still absent.
8. The 7.60255-EPE method still runs PromptStereo at every target frame and remains approximately a 2.2-FPS accuracy system.
9. Official camera poses still bypass real encoders, hand-eye calibration, and synchronization. Non-rigid generalization remains decisively negative.

## 5. Ranked Fatal Issues And Minimum Fixes

1. **No unbiased confirmation.** Four development-exposed SCARED datasets cannot establish cross-system or clinical generalization, regardless of bootstrap sophistication.

   **Minimum fix:** one frozen evaluation on at least eight genuinely unseen independently labelled calibrated robotic sequences from at least two acquisitions.

2. **No doctoral-level original contribution.** Fixed-anchor reprojection is classical, while ZNCC and native-confidence refresh both fail. The oracle leaves only 11.39% EPE headroom, so the previous requirement of a 10% label-free gain would require recovering almost the entire GT oracle benefit.

   **Minimum fix:** either produce one causally motivated mechanism that changes the estimator rather than another scalar selector, or explicitly position KMM as a rigorous systems chapter rather than the dissertation’s central doctoral innovation.

3. **The classical adjudication remains incomplete.** The new direct-anchor comparisons do not implement the requested stateful baselines.

   **Minimum fix:** implement actual frame-to-frame recursive propagation, actual periodic rolling anchors whose age varies from zero to `N-1`, and a proper uncertainty-weighted surfel or TSDF map. Match neural observations, poses, fallback, and target frames.

4. **Long-horizon safety is unresolved.** Fixed-current KMM still regresses EPE and MAE on 3/13 sequences, and no label-free mechanism detects those failures.

   **Minimum fix:** a frozen reject/fallback must prevent material regressions and pass dataset-level EPE, Bad2, and MAE uncertainty. Additional post-hoc confidence statistics are not authorized as independent attempts.

5. **Common-support evidence has limited scope.** A 35.55% mean intersection, with zero support on 138/358 target rows, describes a selected persistent-surface subset. It says little about new surfaces, disocclusions, or full output safety.

   **Minimum fix:** make full-output metrics primary; report intersection results only as mechanism attribution. Also report performance on lost-support and never-supported regions under the same dataset hierarchy.

6. **Practical real-time operation is unsupported.** Current-frame hole filling requires full-rate PromptStereo, so the strongest accuracy result and sparse real-time operating point remain different systems.

   **Minimum fix:** demonstrate the claimed final operating point in a single-stream pipeline at the declared acquisition rate, or remove the real-time claim.

7. **Real robotic inputs and deformable scenes remain outside the evidence.**

   **Minimum fix:** use encoder-derived poses plus measured hand-eye calibration for deployment claims, and remove general non-rigid claims unless a validated deformation fallback is added.

## 6. Exact Next Action

Do not test another confidence or photometric selector.

The next executable action is to correct the long-horizon baseline adjudication on the existing 13-sequence manifest:

- Previous-frame recursion must propagate the state from `t-1` to `t` sequentially.
- Rolling `N={25,100,250,500}` must reset at actual periodic keyframes and therefore use anchor ages `0...N-1`.
- Add an uncertainty-weighted surfel or TSDF baseline with parameters selected only on d1-d3 and frozen for d6/d7.
- Give every method identical PromptStereo observations, current-frame fallback, official poses, and output targets.
- Report full-output EPE, Bad2, MAE, DTCE, coverage strata, dataset-then-clip intervals, and LODO sensitivity.

This closes the remaining executable attribution gap. It cannot supply doctoral novelty or unbiased confirmation. The highest-value action overall remains acquiring the unseen calibrated cohort.

## 7. Exact Round 4 Pass Condition

Round 4 passes only if all conditions hold:

1. Doctoral contribution is **at least 8/10**, the verdict is explicitly **READY**, and no fatal methodological issue remains.
2. A genuinely original label-free memory estimator, not another post-hoc selector, improves fixed-current KMM by at least 10% EPE and metric MAE, does not worsen Bad2 or DTCE by more than 1%, and improves at least 10/13 development sequences.
3. Dataset-then-clip intervals exclude zero for EPE, Bad2, and MAE, with favorable LODO direction for every dataset.
4. The method beats the strongest correctly implemented stateful pose-aware baseline by at least 3% EPE and improves MAE without Bad2 regression on full outputs.
5. On a genuinely unseen independently labelled robotic cohort, it improves EPE and MAE by at least 10% over framewise PromptStereo, beats the strongest pose-aware baseline by at least 3% EPE, improves at least 75% of sequences, and has sequence-cluster intervals excluding zero.
6. Any real-time claim is backed by at least 25 FPS and p95 latency at most 40 ms for the complete single-stream system using real pose/calibration inputs; otherwise that claim is removed.
7. All general non-rigid claims are removed unless an independent deformation-aware evaluation limits moving-region degradation to at most 1%.

The current evidence fails conditions 1, 2, 3 for EPE, 4, 5, and 6. Further rigor around the same fixed-anchor recipe cannot by itself produce a passing Round 4 verdict.

</details>

### Actions Taken for Round 4

- Corrected every `previous-frame` and `rolling` label for the matched
  multi-origin controls to `single-hop origin`.
- Kept full-output 13-sequence metrics as the primary result. Common-support
  numbers are now explicitly limited to mechanism attribution: only 220/358
  target rows have nonzero five-way support.
- Retained the honest 2.2-FPS accuracy-system boundary and removed any
  end-to-end real-time, deformable-scene, or robot-encoder deployment claim.
- Stopped selector development after the two preregistered failures. Stateful
  TSDF/surfel adjudication is left as missing evidence because it cannot repair
  the absent original estimator or unseen cohort within this review loop.

### Round 4 Pre-review Status

This is the maximum configured review round. The evidence supports a rigorous
development-study systems chapter on calibrated, mostly rigid SCARED scenes,
not the requested 8/10 central doctoral contribution. The final reviewer is
asked to enforce the original pass condition without lowering it.

## Strict Doctoral Review Loop, Round 4 (2026-07-31)

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. Final Scores

- Doctoral contribution: **6/10**
- Novelty: **4/10**
- Empirical rigor: **7/10**
- Practical value: **4/10**

The work is a rigorous, unusually honest systems study. It is not an 8/10 central doctoral contribution. Round 4 corrected presentation and stopped invalid rescue attempts, but neither action constitutes novelty.

## 2. Verdict

**NOT READY**

## 3. What Is Fixed

1. The matched 25/100/250/500-frame controls are now correctly described as single-hop origins rather than previous-frame or rolling policies.
2. Full-output 13-sequence metrics remain primary. The five-way common-support analysis is correctly restricted to mechanism attribution.
3. The severe support limitation is disclosed: only 220/358 target rows have nonzero common support, with 35.55% equal-clip mean pixel coverage.
4. Dataset-then-clip bootstrap and leave-one-dataset-out sensitivity are reported. Bad2 and MAE remain favorable under these analyses.
5. Both preregistered label-free anchor rules, ZNCC and PromptStereo native confidence, were rejected without threshold or direction rescue.
6. Development-set boundaries are honest: d8/d9 are target-developed, d6/d7 have historical exposure, d1-d3 are development evidence, and d4/d5 have invalid calibration.
7. Real-time, robot-encoder deployment, deformable-scene, and general non-rigid claims have been removed.
8. Independent static and non-rigid negative results remain disclosed.

These changes improve scientific hygiene. They do not raise methodological novelty.

## 4. Remaining Fatal Issues

1. **No original doctoral-level estimator exists.** Fixed-anchor metric lifting, SE(3) transformation, z-buffering, and current-frame hole filling remain classical operations. Both attempted reliability mechanisms failed. The GT oracle provides only 11.39% EPE headroom, making the required 10% deployable gain implausible without recovering nearly the entire oracle.

2. **There is no unbiased positive confirmation.** Every strong positive result comes from development-exposed SCARED data and the same official pose/calibration ecosystem. The independently rendered static test misses its gate, and the non-rigid test is strongly negative.

3. **The strongest stateful classical adjudication is still missing.** No actual frame-to-frame recursive baseline, periodic rolling policy with ages `0...N-1`, or uncertainty-weighted surfel/TSDF comparison was performed at the long-horizon targets. Correcting labels does not close this methodological gap.

4. **The final EPE claim remains statistically inconclusive.** Dataset-then-clip EPE improvement has a 95% interval of `[-6.1654, 0.4032]`. Fixed-current KMM materially regresses EPE and MAE on 3/13 sequences, with no label-free failure detector.

5. **Common-support evidence is conditional and incomplete.** The fixed anchor is best on the surviving intersection, but that subset excludes most targets in several clips and says little about disocclusions or new surfaces. It cannot support full-sequence reliability.

6. **The strongest accuracy and practical systems are different operating points.** The 7.60255-EPE long-horizon mode uses PromptStereo at every target and remains approximately 2.2 FPS. The faster sparse-observation mode has different accuracy and fallback behavior. No full 25-FPS system exists.

7. **Practical robotic calibration remains unevaluated.** Official camera poses bypass encoder noise, hand-eye calibration, temporal synchronization, and online ingestion. Synthetic pose perturbations cannot substitute for this pipeline.

8. **The claims document still slightly overstates the late-target baseline conclusion.** “Strongest tested classical memory design” is too broad because those shared-support comparisons contain fixed versus single-hop origins, not the missing stateful recursive, periodic rolling, and TSDF/surfel systems.

## 5. Final Defensible Claim

On target-developed SCARED d8/d9 clips, fixed-anchor Kinematic Metric Memory using official poses and calibration improves frozen RRESM predictions by 15.0% EPE, 29.2% Bad2, and 13.6% metric MAE, with all three metrics improving on all eight clips. On development-exposed valid-calibration d1-d3/d6-d7 sequences at matched late targets, fixed frame-0 geometry with current PromptStereo hole filling reduces equal-clip Bad2 and metric MAE relative to framewise PromptStereo, with dataset-hierarchical intervals excluding zero; its 21.6% EPE reduction remains statistically inconclusive. Fixed frame-0 geometry also outperforms the tested single-hop later-origin variants on their shared visible support.

This is evidence that an accurate persistent metric anchor can be more reliable than later stereo observations in calibrated, mostly rigid SCARED scenes. It is not evidence of a novel general memory estimator, unbiased cross-system generalization, deformable-tissue robustness, real robot-encoder deployment, or end-to-end real-time operation.

## 6. Final Loop Decision

The strict doctoral review loop **terminates at Round 4 without passing**.

The mandatory conditions are unmet:

- Doctoral contribution is 6/10, below 8/10.
- Verdict is NOT READY.
- No successful original label-free memory mechanism exists.
- No genuinely unseen calibrated robotic cohort exists.
- Correct stateful classical baselines remain missing.
- EPE uncertainty still crosses zero.
- No full real-time robot-input pipeline exists.

The work should be retained as a rigorous calibrated-SCARED systems chapter and negative-mechanism study. Passing the elevated defense bar requires a new original estimator and genuinely independent confirmation; further wording changes or additional analysis of the same exposed cohorts cannot achieve it.

</details>

### Final Loop Decision

The loop reached its configured maximum of four rounds and did not pass the
user's strict threshold. The result is retained as a calibrated-SCARED systems
chapter with strong Bad2/metric-MAE evidence and a statistically inconclusive
EPE claim. It is not represented as a doctoral centerpiece or a completed
real-time clinical system.

## SLAM3R/KMM Mechanism Review (2026-07-31)

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## 1. Scores and verdict

- Doctoral contribution: **6/10**
- Method novelty: **4/10**
- Empirical rigor: **6.5/10**
- Practical value: **5/10**

**FAIL / NOT READY.** The current evidence does not meet the 8/10 doctoral
threshold.

The strongest defensible conclusion is that, on short and mostly rigid SCARED
sequences with official calibration and camera poses, a fixed first-frame
metric anchor reliably improves natural-image-pretrained PromptStereo.
Datasets1--3 improve by 30.60% EPE, 48.94% Bad2, and 28.62% MAE; the
historically exposed datasets6/7 cohort reproduces 28.06%, 55.59%, and 25.46%
improvements. This supports the observation that a reliable metric anchor can
be preferable to difficult later framewise predictions. It does not establish
a new general video-depth estimator, non-rigid adaptation, independent
generalization, or end-to-end real-time performance.

## 2. Fatal issues

1. There is no unbiased final test. Datasets6/7 have historical development
   exposure and datasets8/9 were used in earlier target development.
2. The core operations are not doctoral-level novelty. Metric lifting, SE(3)
   transforms, z-buffering, and hole filling are classical; SLAM3R, optimal
   transport, and the learned gates did not transfer.
3. Long-horizon and non-rigid behavior remains unsolved. Anchor-age error
   grows, 3/13 long sequences regress, and the independent non-rigid result is
   strongly negative.
4. The best system depends on official poses and its full high-accuracy path
   is about 2.2 FPS. Only the KMM module is real-time.
5. Stateful TSDF/surfel and true recursive fusion controls remain incomplete.
6. Evidence comes from one data ecosystem and does not establish cross-device,
   cross-tissue, or clinical generalization.

## 3. Only recommended next mechanism

Test **CoTracker3 residual-deformation KMM**, rather than tuning SLAM3R or
optimal transport:

\[
u_{\mathrm{rigid}}(x)=\pi(T_tX_0(x))-x,\qquad
\delta u(x)=u_{\mathrm{CoTracker3}}(x)-u_{\mathrm{rigid}}(x).
\]

Use the official online pretrained tracker on a regular first-frame grid.
Interpolate only visible, reliable residual tracks, and render KMM points at
the rigid projection plus this residual. Metric depth remains entirely from
calibrated KMM; CoTracker3 only corrects the non-rigid image-plane landing
position. Existing PromptStereo remains the fallback outside visible support.

## 4. Preregistered gate

- Datasets1--3 seed-0 pilot: at least 5% EPE and MAE gain over KMM, Bad2
  regression at most 0.2 percentage points, and at least 8/11 EPE clip wins.
- Frozen datasets6/7: at least 5% EPE and MAE gain, no Bad2 regression, at
  least 6/8 EPE clip wins, and sequence-clustered EPE/MAE intervals below zero.
- Thirteen long sequences: at least 5% EPE and MAE gain, no Bad2 regression,
  and at least 10/13 sequence wins.
- Only if all gates pass may the frozen method be run once on datasets8/9.
  Because of historical exposure, that result remains a replication rather
  than an unbiased test.

</details>

### Decision

The review remains at **6/10, NOT READY**. Direct SLAM3R metric fusion,
optimal-transport depth alignment, and the SLAM3R deformation gate are closed.
The next loop is restricted to one CoTracker3 residual-deformation KMM pilot.

## Foundation-graft review (2026-08-01)

### Reviewer assessment

- Doctoral contribution: **6/10**
- Novelty: **4/10**
- Empirical rigor: **7/10**
- Practical value: **4/10**
- Verdict: **NOT READY**

The failed Metric Anything and MapAnything pilots strengthen the negative
evidence but do not increase the contribution score. Metric Anything remains
at 9.535 EPE after label-free per-frame scale calibration, so the failure is
not merely monocular scale. MapAnything remains far behind KMM even when given
RGB, intrinsics, official poses, and metric depth, so the failure is not merely
missing multi-view or geometric inputs. KMM already covers essentially all
pixels in the short clips, leaving no meaningful monocular completion region.
The only supported contribution remains fixed-anchor calibrated geometry.

The reviewer permitted one final direct module test: official BridgeDepth
`rvc_pretrain` at frame 0 followed by unchanged full-update KMM. The
predeclared development gate required all three aggregate metrics to improve
by at least 5%, at least 8/11 EPE and MAE clip wins, no dataset-level EPE
regression, and at least 8/11 frame-0 wins over PromptStereo.

### Decision

The BridgeDepth gate was stopped after the first four parallel frame-0
predictions. BridgeDepth lost all four, regressing their macro EPE by 4.33%,
Bad2 by 11.33%, and metric MAE by 3.56%. Since at most seven of the eleven
clips could then be wins, the required 8/11 anchor gate was mathematically
unreachable. BridgeDepth-KMM and datasets6--9 were not evaluated.

Round 5 therefore remains **6/10, NOT READY**. CoTracker3, Metric Anything,
MapAnything, and BridgeDepth anchor replacement are closed. No further
foundation-model selector or checkpoint sweep is justified by these results.

## Frozen d1--d7 to d8/d9 Evaluation (2026-08-01)

### Prior Reviewer Decision

The reviewer rated the short-clip PromptStereo + fixed-anchor KMM evidence
**7/10, Almost**. The requested single highest-value experiment was a frozen,
paired comparison of the same base estimator with and without KMM on eight
held-out clips. The preregistered primary gate required both equal-clip macro
EPE and metric MAE to improve by at least 5%, with at least 6/8 clips improving
on both endpoints. Bad2 and runtime were secondary endpoints.

The reviewer also required an explicit protocol caveat: d8/d9 cannot be called
untouched because earlier work in the same research process had inspected
results on these datasets. A new frozen evaluation is therefore replication
evidence, not a retrospectively restored blind test.

### Frozen Protocol

- Development/training: d1--d5.
- Model/configuration selection: d6/d7.
- Final inference cohort: d8k0--d8k3 and d9k0--d9k3, 20 frames per clip.
- Base: released PromptStereo `unlimited_576`, DepthAnything-V2-L,
  input height 512, 32 recurrent updates.
- KMM: frame-0 fixed metric anchor, official calibration and camera poses,
  full current-frame PromptStereo fallback, `innovation_scale=1.0`.
- `innovation_scale=1.0` was selected on d6/d7 and was not changed after
  reading d8/d9.
- Aggregation: frame mean followed by equal-clip macro mean.

### Frozen Result

| Method | EPE (px) | Bad2 | Metric MAE (mm) |
|---|---:|---:|---:|
| PromptStereo | 1.59343 | 20.2212% | 1.50917 |
| PromptStereo + KMM | **1.37920** | **14.0006%** | **1.25976** |
| Relative improvement | **13.44%** | **30.76%** | **16.53%** |

KMM improves EPE on 6/8 clips, Bad2 on 7/8, and metric MAE on 6/8. It
therefore passes the preregistered aggregate EPE/MAE and clip-direction gates.
Dataset-level sensitivity is heterogeneous: d8 improves by 33.44% EPE,
69.94% Bad2, and 29.26% MAE, while d9 improves by 2.58%, 7.62%, and 5.41%.

The KMM update itself processes the eight clips at 12.93--14.16 FPS in the
current implementation. This is module throughput, not end-to-end throughput;
the high-accuracy PromptStereo base remains the full-system bottleneck.

The exact machine-readable result is stored at
`results/final_d89_prompt_kmm_source_frozen.json`.

### Pre-review Status

The frozen paired experiment clears the exact numerical gate requested by the
prior reviewer. Claims remain restricted to calibrated, mostly rigid SCARED
videos with official poses. The review must decide whether the large d8 effect,
small d9 EPE effect, historical d8/d9 exposure, classical KMM operations, and
non-real-time base still prevent an 8/10 doctoral verdict.

### Strict Reviewer Response

## 严格审稿结论

1. **博士贡献分：7.0/10**

2. **Verdict：ALMOST**

3. **未达到 8/10。**

结果文件中的总体值、逐段胜负和所给摘要一致。但当前证据仍不足以把它定为可独立支撑答辩的博士核心贡献。

主要原因不是总体增益小，而是证据结构不够强：

- d8/d9 曾被旧路线查看，因此本轮虽未调参，也只能称为“冻结配置复现”，不能称为 untouched final test。
- 总体增益明显由 d8 驱动；d9 的 EPE 仅改善 2.58%，并在 d9k1、d9k3 出现退化。这否定了“跨 SCARED 数据集稳定有效”。
- 20 帧结果只支持短时、准确位姿、大体刚性场景。
- KMM 模块达到视频速率，但高精度完整系统约 2.5 FPS，不能以实时系统作为博士贡献。
- fixed-anchor SE(3) reprojection本身主要是经典几何，博士价值来自严格验证和机器人内镜特定问题，而非基础算法新颖性。

## 当前最强可诚实主张

> 在完全由 d6/d7 选择并冻结的 PromptStereo unlimited-576、fixed-anchor KMM 和 `innovation_scale=1.0` 配置下，本轮未使用 d8/d9 调参。对 d8/d9 八段短序列的 equal-clip macro 评估中，KMM 相对 PromptStereo 将 EPE、Bad2 和 metric MAE 分别降低 13.44%、30.76% 和 16.53%，对应 6/8、7/8 和 6/8 clips 改善。收益具有明显数据集依赖性：d8 改善强，d9 仅获得有限总体改善，并有两个 clips 出现局部退化。因此证据支持 KMM 在准确标定、位姿可用且大体刚性的机器人内镜短序列中具有显著但非普适的有效性。

不能称为：

- untouched test-set generalization；
- 跨数据集稳定改善；
- 通用内镜或非刚体组织方法；
- 高精度实时 pipeline；
- 所有序列均可靠改善。

## 唯一最高价值下一实验

进行一次**全新、独立直接渲染的 mostly-rigid endoscopy prospective test**。

使用已有独立 renderer 生成此前从未查看的多条校准双目机器人轨迹，并直接输出 dense metric depth 和真实 camera poses。方法、alpha、评测代码全部保持当前冻结状态，只允许用 d1–d7 完成任何开发，生成后一次性比较 PromptStereo 与 PromptStereo+KMM，不得根据结果修改参数。

预声明通过条件：

- equal-trajectory macro EPE 和 metric MAE 均改善至少 5%；
- 至少 75% 轨迹两项同时改善；
- 不允许总体结果由单一轨迹贡献；
- 公开完整逐轨迹结果和负例。

这一个实验的价值最高，因为它同时绕开 d8/d9 历史暴露和 SCARED GT/官方 pose 的共同几何链，并直接检验方法在其声称的“校准、mostly-rigid、准确位姿”适用域内是否成立。若通过，结合现有真实 SCARED 结果，可升至约 **8/10**；若仍表现出 d9 式高度异质性，则该方法只能作为有限场景的辅助章节，不能作为博士核心贡献。

## Prospective Direct-rendered Confirmation Protocol (preregistered)

This protocol is frozen before rendering or model inference.

- Cohort: Colon-III, Colon-IV, SmallIntestine, and Stomach-III, with
  deterministic trajectories 0 and 1 on each anatomy (eight trajectories).
  Stomach-I is excluded because it was used by the historical renderer pilot.
- Each trajectory contains 20 rigid frames at 640x360, with a parallel,
  rectified stereo rig (`fx=fy=338 px`, baseline `4.4 mm`). Mesh coordinates,
  camera translations, depth, and baseline are all in millimetres.
- GT depth is left-camera optical-z. Positive left disparity is defined as
  `fx * baseline_mm / optical_z`. KMM receives only the rendered images,
  calibration, and exact left-camera world-to-camera poses; it does not read
  GT depth, disparity, or masks.
- Endoscopic appearance is fixed in the renderer: deterministic procedural
  mucosal colour, roughness 0.24, camera-coupled warm and cool point lights,
  and deterministic light-intensity variation. No appearance parameter may be
  changed after any model output is observed.
- Renderer-only QC is fixed before inference: every trajectory must have mean
  valid GT coverage at least 70%, final camera translation from frame 0 at
  least 4 mm, positive disparity equal to `fx*B/Z` to numerical precision,
  and consistent stereo/pose conventions. If any trajectory fails, the
  confirmatory experiment is invalid and no trajectory may be replaced.
- Both methods use the identical GT-only evaluation mask:
  finite depth and disparity, `depth > 0`, and `0 < disparity < 576`.
  All 20 frames, including frame 0, are included. Metrics are first averaged
  over frames and then equally over trajectories.
- Frozen estimator: PromptStereo `unlimited_576`, DepthAnything-V2-L,
  input height 512, 32 updates. Frozen KMM: frame-0 anchor, exact calibration
  and pose, current PromptStereo fallback, `innovation_scale=1.0`.
- Confirmation requires equal-trajectory macro EPE and metric MAE improvements
  above 5%, at least 6/8 trajectories improving on both, and positive EPE and
  MAE improvement after leaving out any one anatomy. All trajectories and
  negative cases will be reported.

## Round 7 Prospective Result: KMM Confirmation Failed

The preregistered eight-trajectory direct-rendered experiment was completed
without changing the frozen method. All renderer-only QC checks passed.

| Method | EPE (px) | Bad2 | Metric MAE (mm) |
|---|---:|---:|---:|
| PromptStereo | **0.27296** | **1.03778%** | **0.41043** |
| PromptStereo + KMM | 0.29367 | 1.07189% | 0.48925 |
| Relative improvement | -7.59% | -3.29% | -19.21% |

KMM wins only 2/8 trajectories in EPE, 3/8 in Bad2, and 1/8 in metric
MAE. It fails every preregistered confirmation gate. The strong SCARED result
therefore remains a benchmark- and assumption-specific result; KMM is not a
universally beneficial core estimator and cannot by itself support the main
doctoral claim.

## RRESM WTRefine Source-only Graft: Rejected

The released RRESM WTRefine module was trained with seed 0 for 2,000 updates
using cached PromptStereo/VDA features from SCARED d1--d5 only. Its frozen
checkpoint was then evaluated on the eight d6/d7 anchor frames. EPE changes
from 1.04782 to 2.79147, Bad1 from 30.1390% to 64.0850%, and Bad2 from
8.5368% to 42.6394%. Every clip regresses. This is decisive backbone/domain
incompatibility, so WTRefine is closed without d8/d9 inference.

## Round 8 Independent Reviewer Responses

### Reviewer A

结论：有条件 GO 一个最小 pilot，但不能直接升格为主线。值得测试的是
SCARED-free EndoMatcher 特征进入立体相关体；不应使用官方权重，也不建议先做
稀疏视差蒸馏。

- EndoMatcher 的 SCARED PCK@5 不是 zero-shot；SCARED 被纳入 Endo-Mix6
  训练，且官方匿名切分无法审计到原始 d1--d9。因此官方权重不可作为独立
  d8/d9 证据。
- 从头去除 SCARED 的四公开域版本可以做 pilot，但必须称为
  `Endo-Mix4-public`，不能声称复现完整 Endo-Mix6。
- 最小实验是在 PromptStereo 极线相关体前加入冻结 EndoMatcher 的 1/8
  特征相关，只训练 1x1 投影和标量门；d1--d5 训练，d6/d7 冻结选择。
- 通过条件是 equal-clip EPE、Bad2、metric MAE 均至少改善 5%，至少
  6/8 clips 三项同时改善，d6/d7 均不反转，任一 clip 不恶化超过 10%，
  且额外 p50 延迟不超过 25%。

### Reviewer B

结论：候选中没有“现成权重直接拼接、无泄漏且大概率再涨 5%”的方案。
最高概率方向仍是 EndoMatcher 引导的 PromptStereo 极线代价体，但必须使用
不含 d6--d9 的干净权重。建议在 `match_left/right` 与
`build_gwc_volume` 之间加入 EndoMatcher 水平极线余弦代价体，用恒等初始化
的 1x1x1 卷积融合；第一轮只训练融合层、hourglass 和 classifier。

该建议的依据是 EndoMatcher 直接针对内窥镜弱纹理、重复纹理和照明变化，
且新证据进入对应误差的源头，而不是进行已多次失败的输出后融合。主要风险是
官方权重含 SCARED，公开仓库又缺少 README 所列训练入口，干净重训需要补充
最小训练程序。DFI-OmniStereo 的相机几何不匹配，DV-Stereo 尚无可执行代码，
RRESM 的公开增益与绝对精度均不足，因此不建议作为新主线。

## Round 8 Frozen PromptStereo-PPMStereo Anchor Result

The d6/d7-selected cross-model anchor was evaluated once on d8/d9 without
changing its fusion or KMM settings.

| Method | EPE (px) | Bad2 | Metric MAE (mm) |
|---|---:|---:|---:|
| PromptStereo | 1.59343 | 20.2212% | 1.50917 |
| PromptStereo-PPMStereo anchor + KMM | 1.40200 | 14.6679% | 1.29110 |
| Relative improvement | 12.01% | 27.46% | 14.45% |

The cross-model method improves EPE and Bad2 on 7/8 clips and metric MAE on
8/8. However, its EPE is worse than the already frozen PromptStereo-only KMM
result of 1.37920 px. It is therefore retained as a useful ablation but
rejected as the main method. No d8/d9 retuning will be performed.

The machine-readable result is
`results/final_d89_prompt_ppm_cross_kmm_frozen.json`.

## Round 9 Source-only Estimator Pilots

All pilots in this round trained only on valid-calibration d1--d3 and used
d6/d7 for the frozen gate. Dataset8/9 was not used for training or selection.

- A zero-initialized residual epipolar volume from frozen DPT features was
  inserted before PromptStereo's initial cost-volume hourglass. The scalar
  version changes d6/d7 EPE by only +0.095% at its best learning rate while
  worsening Bad2 by 0.176%. A groupwise 1x1x1 fusion changes EPE by +0.244%
  but worsens Bad2 by 0.541% and metric MAE by 0.338%. Both miss the 5% gate.
- A frozen four-frame MVSAnywhere bundle search was tested on d1k1, d2k1,
  d2k4, and d3k3. It worsens frame-0 EPE from 1.021/0.501/1.569/0.944 to
  2.893/2.806/4.200/3.945 px. The branch was stopped before d6/d7.
- A d1--d3 fitted affine metric-depth correction improves some d6 clips but
  strongly degrades all tested d7 anchors. It is rejected without KMM or
  dataset8/9 evaluation.

The failed adapter implementation was removed from the main code after its
machine-readable artifacts were retained in `/dev/shm`. These negative pilots
do not increase the contribution claim.

## Round 9 Strict Thesis Verdict

- Doctoral core contribution: 6/10
- Method novelty: 4/10
- Empirical rigor: 7/10
- Practical value: 4/10
- Verdict: NOT READY

The reviewer accepts the SCARED-specific frozen result but rejects an 8/10
doctoral-core claim because the prospective cohort is negative, d8/d9 has
historical exposure, the surviving KMM operations are classical, the complete
high-accuracy system is about 2.5 FPS, and the method fails outside short,
accurately posed, mostly-rigid sequences.

## Round 10: Asymmetric Real-time Stereo Memory

A new released real-time backbone was screened without using datasets8/9.
Official LAS2-H/L were first compared on all eight datasets6/7 clips. The
frozen system uses LAS2-L only for the frame-0 anchor, LAS2-S for current
disocclusion fallback, and KMM entirely at 512x640 before one final native
upsampling operation. The frozen settings are `max_disp=192`,
`innovation_scale=1.0`, and `calibration_scale=0.5`.

On datasets6/7, framewise LAS2-S reaches 1.93005 EPE, 22.2063% Bad2, and
1.54799 mm MAE. The asymmetric KMM system reaches **1.36225 EPE, 10.1738%
Bad2, and 1.09601 mm MAE**, improvements of **29.42%, 54.18%, and 29.20%**.
All three metrics improve on all eight clips.

After the configuration was frozen, a single datasets8/9 inference produced:

| Method | EPE | Bad2 | Metric MAE |
|---|---:|---:|---:|
| LAS2-S framewise | 1.67237 | 21.6004% | 1.56168 mm |
| Frozen asymmetric KMM | **1.39860** | **14.4303%** | **1.27861 mm** |
| Relative improvement | **16.37%** | **33.19%** | **18.13%** |

EPE and Bad2 improve on 7/8 clips and metric MAE on 8/8. The exception is
d9k3, where EPE and Bad2 regress by 2.50% and 3.89% while MAE improves by
1.25%. Relative to frozen framewise PromptStereo, the final system improves
EPE, Bad2, and metric MAE by 12.23%, 28.64%, and 15.28%. It is 1.41%,
3.07%, and 1.50% worse than the much slower PromptStereo-KMM accuracy result.

A single-A100 steady-state in-memory benchmark includes input transfer and
resize, LAS2-S inference, half-resolution KMM, and native output upsampling.
Over 100 timed frames it reaches **84.11 FPS**, with p50/p95 latency of
**11.89/11.95 ms** and 383.85 MiB peak allocated VRAM. Disk I/O is excluded.
The one-time LAS2-L frame-0 model cost is 27.81 ms.

This round resolves the previous fatal accuracy-versus-real-time split:
one frozen operating point is both substantially more accurate than its
real-time framewise backbone and faster than the 25 FPS requirement. It does
not resolve the independent-cohort failure, historical d8/d9 exposure,
official-pose assumption, or the limited algorithmic novelty of calibrated
fixed-anchor reprojection.

Source-only attribution on datasets6/7 separates the two asymmetric components.
Replacing the LAS2-L frame-0 anchor with LAS2-S regresses EPE, Bad2, and metric
MAE by 5.54%, 9.96%, and 7.64%, respectively. Keeping the LAS2-L anchor but
removing per-frame LAS2-S updates regresses the same metrics by only 1.01%,
0.16%, and 0.78%. The defensible mechanism is therefore high-capacity sparse
metric anchoring plus pose-conditioned memory; the small current-frame model
is chiefly a low-cost disocclusion fallback rather than the source of the
headline accuracy gain.

Machine-readable evidence:
`results/final_las2_asymmetric_kmm_frozen.json`.

## Round 10 Strict Thesis Verdict

- Doctoral core contribution: 6.5/10
- Method novelty: 4.5/10
- Empirical rigor: 6.0/10
- Practical value: 7.0/10
- Verdict: NOT READY

The reviewer accepts the new 84.11 FPS accuracy/throughput Pareto point as a
strong systems chapter, but not as the central doctoral contribution. The
remaining fatal issues are historical datasets8/9 exposure, dependence on
official poses, negative prospective and non-rigid evidence, short 20-frame
evaluation, and the classical nature of SE(3) lifting and z-buffer rendering.
The result must be described as calibrated, mostly-rigid robotic endoscopy
rather than general surgical-video depth.

## Round 11: Source-only LAS2 Anchor Adaptation

The next minimal experiment keeps the validated asymmetric-memory design and
adapts only the accuracy-critical LAS2-L anchor. The feature network and
normalization layers remain frozen; only `cost_agg` and `refine_1/2/3` train
on the first 20 frames of datasets1--3 with seed 0. Two 150-step pilots compare
the released Smooth-L1 objective with the paper-motivated `tau=10` truncated
variant. Datasets6/7 remain the selection cohort and datasets8/9 are not read.

Both variants fail the frozen datasets6/7 frame-0 gate. Official LAS2-L reaches
1.10975 EPE, 9.5999% Bad2, and 1.07987 mm MAE. Smooth-L1 adaptation regresses
to 1.36099/14.7793%/1.55511, while truncated adaptation reaches
1.34341/15.0928%/1.49651. Neither variant wins EPE on any of the eight clips.
The branch is closed before KMM or datasets8/9 evaluation, and the failed
checkpoints and single-use training entry point are removed.

## Round 12 (2026-08-01T18:52:26+08:00)

### Assessment (Summary)

- Score: 6.5/10
- Verdict: NOT READY
- FlexEndo recurrent-tail CV improves EPE/depth MAE by 7.69%/32.45%, but is
  static, development-exposed, device-specific, and transfers negatively to
  SCARED.
- Corrected SCARED datasets1--3 recurrent-tail adaptation also fails the
  datasets6/7 anchor gate.
- The remaining fatal gap is an unavailable sealed external calibrated
  robotic-video cohort with independent metric GT.

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

## Re-score

| Dimension | Score | Assessment |
|---|---:|---|
| Doctoral core contribution | **6.5/10** | Strong SCARED systems result, but no transferable original method |
| Method novelty | **4.0/10** | KMM is classical geometry; recurrent-tail adaptation is standard fine-tuning |
| Empirical rigor | **7.5/10** | Corrected masks, group CV and cross-device falsification improve rigor |
| Practical value | **7.0/10** | 84.11 FPS is meaningful, but depends on official poses and SCARED conditions |

**Verdict: NOT READY**

The new experiments improve the credibility of the boundary, not the doctoral
contribution. Negative transfer experiments are useful evidence but earn no
novelty credit.

## Supported Claims

1. Released LAS2-L without SERV-CT fine-tuning substantially outperforms SAV
   under the corrected identical SERV-CT protocol and exceeds the best numbers
   in the original 2022 HSM table. This is strong static endoscopic stereo
   transfer, not current SOTA, because SERV-CT has 16 pairs from two samples.
2. Under four-fold acquisition-group CV, recurrent-tail adaptation improves
   equal-group FlexEndo EPE by 7.69% and depth MAE by 32.45%, with all eight
   groups improving both. Bad2 improves only 3.16% on 6/8 groups. All groups
   had prior zero-shot exposure, so this is development CV, not sealed
   generalization.
3. Flex-trained tails do not transfer to SCARED d6/d7, and SCARED d1-d3
   recurrent-tail training substantially regresses d6/d7. The evidence rejects
   a general transferable recurrent-tail adaptation claim.
4. LAS2-L anchoring, LAS2-S fallback and pose-conditioned KMM remain a strong
   84.11-FPS operating point on development-exposed, short, calibrated SCARED
   sequences.

## Claims Not Supported

- A transferable endoscopic adaptation method;
- external validation of KMM or pose-conditioned memory;
- sealed Flex generalization or current SERV-CT SOTA;
- general video, non-rigid, cross-device, or clinical performance;
- end-to-end deployment using real robot encoder and hand-eye inputs;
- doctoral novelty from recurrent-tail fine-tuning.

## Fatal Gaps

1. No original mechanism survives transfer. Flex adaptation is standard
   recurrent-tail fine-tuning and fails SCARED; the remaining positive method
   is the classical fixed-anchor KMM composition.
2. No unbiased external end-to-end validation exists. SERV-CT and Flex are
   static, d8/d9 are historically exposed, and the prospective rendered KMM
   experiment failed.
3. The practical claim uses official poses, short clips and one SCARED
   ecosystem. It lacks sealed multi-device video, real hand-eye inputs,
   sequence-level uncertainty, and evidence against harmful memory.

## Exactly One Next Action

Run a sealed external calibrated robotic-video confirmation of the completely
frozen LAS2-L/LAS2-S/KMM pipeline. Use at least eight unseen sequences from two
independent acquisitions/devices, at least 100 continuous frames per sequence,
real encoder poses and measured hand-eye calibration, and metric GT independent
of the supplied poses. Compare to LAS2-S and the strongest matched pose-aware
baseline with equal-sequence aggregation and paired bootstrap.

Acceptance requires at least 10% EPE/depth-MAE gains over LAS2-S, at least 5%
EPE gain over the strongest pose-aware baseline, Bad2 improvement without
aggregate Bad1 regression, 6/8 sequence wins, no sequence EPE regression above
10%, confidence intervals excluding zero, and p95 latency at most 40 ms.

Failure fixes the thesis position as a strong SCARED-specific systems chapter,
not an 8/10 doctoral core method.

</details>

Reviewer correction: FlexEndo Bad1 is 73.5006% to 71.9925%, so it improves by
2.05%; the raw review reversed this direction. This correction does not change
the score or fatal gaps.

### Actions Taken

- Corrected SERV-CT color-label masking and reran SAV/LAS2-L identically.
- Audited Flex disparity geometry and ran four frozen input scales.
- Ran four-fold paired colon/stomach recurrent-tail CV on four A100s.
- Tested every Flex-trained fold on all 8x20 SCARED datasets6/7 frames.
- Corrected sparse SCARED GT resizing to masked bilinear and reran its
  source-only recurrent-tail pilot.

### Results

- SERV-CT LAS2-L improves EPE/Bad3 over SAV by 27.95%/62.31%.
- FlexEndo EPE: 5.5184 to 5.0940 (7.69%, 8/8 wins).
- FlexEndo depth MAE: 0.6474 to 0.4373 mm (32.45%, 8/8 wins).
- FlexEndo Bad2: 53.9496% to 52.2470% (3.16%, 6/8 wins).
- Flex-to-SCARED transfer is negative. The best fold gains 0.16% EPE but
  regresses Bad2/MAE by 0.26%/0.62%.
- Corrected d1--3 SCARED recurrent-tail adaptation regresses d6/d7 anchor
  EPE/Bad2/MAE by 7.03%/20.60%/9.57%.

### Status

The loop stops at NOT READY because its only remaining high-value action needs
a new sealed calibrated robotic-video cohort not present locally. More tuning
on exposed cohorts would not resolve the reviewer objection.

## Method Description

The surviving video system uses released LAS2-L once for a high-quality metric
stereo anchor, released LAS2-S on later frames for inexpensive current-view
support, and pose-conditioned metric memory to lift, transform, visibility-test
and reproject the anchor using calibrated camera poses. Memory and fusion run
at half resolution before one native upsampling step.

FlexEndoStereo supplies a separate static result: LAS2-H feature extraction and
cost aggregation stay frozen while only the official recurrent refinement tail
is trained under acquisition-group CV. This improves device-internal metric
accuracy but is excluded from the SCARED video pipeline because cross-device
transfer is negative.

## Paper Narrative Loop — Round 1 (2026-08-05T20:55:08+08:00)

### Assessment (Summary)

- Score: 3/10
- Verdict: NOT READY
- Key criticisms: development metrics violated the requested reporting policy;
  Accuracy and Stream appeared as incompatible systems; FPS blanks created a
  false comparison; the experiment section read as an intervention diary; and
  the eight-page qualitative atlas was repetitive and outcome-selected.

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Score: 3/10**

**Verdict: NOT READY**

**Proposed thesis:** Strong pretrained stereo predictions can be adapted to endoscopic video by using the same rectified RGB stream to correct their disparity gauge and transport reliable anchor geometry over time.

**Critical Weaknesses**

1. **The paper directly violates the binding split requirement.** Development metrics appear in the abstract, introduction, main Tables II–III, Figs. 3 and 5, multiple appendix tables/figures, and the runtime claim.

   **Minimum edit:** Delete every datasets6–7 result, sweep, plot, percentage, latency, FPS, and mechanism map, including all d7k3 numbers. Retain only a prose or split-role statement that datasets6–7 were used for development. Search the compiled PDF, not only source labels, for all leaked numeric values.

2. **Accuracy and Stream are materially different systems, not two compute settings of one method.** Accuracy uses PromptStereo, SIFT-CGM, BiDA8, and ESC; Stream uses LAS2-L/S, KLT-CGM, and no ESC or BiDA8.

   **Minimum edit:** Make Accuracy the primary evaluated method. Present Stream explicitly as a separate causal deployment instantiation with a different dense prior and only CGM. Replace the branching Fig. 2 with one conceptual correction wrapper; use a small configuration table to disclose exactly which components each instantiation contains.

3. **Removing forbidden development results eliminates the paper’s only controlled evidence for CGM.** The final Accuracy result versus SAV changes the prior, CGM, BiDA8, and ESC simultaneously. The datasets8–9 before/after comparison isolates ESC only.

   **Minimum edit:** Restrict empirical claims to the complete Accuracy system and the frozen datasets8–9 ESC before/after result. Present CGM as a derived component selected during development, not as quantitatively isolated in this paper. Remove all numerical CGM/BiDA attribution and cross-mode effect comparisons.

4. **Table I’s FPS column is not a valid comparison and is also sourced from forbidden d7.** Seven methods have blanks, Accuracy has no timing, and only Stream reports 26.4 FPS.

   **Minimum edit:** Remove the FPS column, every d7 latency/FPS value, and all “real-time” or deadline claims. Without comparable datasets8–9 end-to-end timing already available, do not retain a runtime table.

5. **The main experiments still read as an intervention diary.** The reader must reconstruct the actual final system from several plots and chained ablations.

   **Minimum edit:** Consolidate all final datasets8–9 metrics into one aggregate table, including the Accuracy-without-ESC row. Move per-clip results to one appendix table. Delete the paired plot, sequence line plot, development mechanism table, gauge table, and d7 mechanism visual.

6. **The qualitative package is repetitive and outcome-selected.** Eight full atlas pages make the artifact feel unedited. Per-frame ROIs maximize SAV-to-Accuracy improvement using ground truth.

   **Minimum edit:** Keep one strong main datasets8–9 comparison and at most one appendix composite. Use shared full-frame error scales and full-frame EPE; avoid independently optimized ROIs or use one fixed ROI per clip with explicit selection disclosure.

7. **The statistical language is too strong for eight clips.** A descriptive clip-bootstrap interval does not “confirm a distributed sequence gain.”

   **Minimum edit:** Call it descriptive and report six of eight wins plus the two regressions without inferential language.

8. **Calibration wording remains easy to overread.** The system requires calibrated pre-rectification and `f_xB` for millimetres.

   **Minimum edit:** Consistently say “no calibration consumed after pre-rectification” and “pixel disparity output; metric depth requires downstream rig calibration.”

</details>

### Actions Taken

- Replaced the two-branch architecture with one correction wrapper: frozen
  dense prior, temporal canonical transport, epipolar gauge correction, fusion.
- Made Accuracy the primary system and disclosed Stream as a separate causal
  instantiation rather than a runtime mode.
- Removed every datasets6–7 metric, plot, sweep, latency, and mechanism map;
  only the nonnumeric split role remains.
- Removed FPS from the baseline table and moved datasets8–9 system timing to a
  separate deployment paragraph and appendix profile.
- Deleted paired plots, sequence plots, development sensitivity figures, d7
  qualitative evidence, and six of eight atlas pages.
- Consolidated datasets8–9 evidence into one aggregate table and one eight-clip
  EPE/DTCE table; retained one full per-clip appendix table.
- Changed qualitative ROIs from independently selected per frame to one fixed
  coordinate selected from mean clip improvement.
- Reframed the bootstrap interval as descriptive and reported both regressions.

### Results

- Main body reduced from six dense diary-like pages to five compact pages;
  complete PDF reduced from 21 to 11 pages.
- The compiled PDF contains no datasets6–7 numeric result and no d7 clip result.
- Main Table I has no missing FPS cells and isolates the datasets8–9 ESC effect
  as 1.5437 to 1.4857 EPE with every other final-system component fixed.
- Main qualitative evidence uses one fixed ROI across all four d8k2 frames and
  directly shows raw disparity plus matched error scales.

### Status

Continuing to Round 2 for strict narrative re-review.

## Paper Narrative Loop — Round 2 (2026-08-05T21:23:13+08:00)

### Assessment (Summary)

- Score: 6/10
- Verdict: ALMOST
- The paper now has one conceptual story: rectified stereo RGB supplies both
  temporal geometry and an epipolar disparity gauge to correct a frozen prior.
- Accuracy and Stream are disclosed as different implementations, and no
  datasets6--7 numerical result appears in the compiled paper.

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Score: 6/10**

**Verdict: ALMOST**

The paper now has one clear conceptual story: the same rectified RGB stream
supplies temporal geometry and an epipolar disparity gauge to correct a frozen
prior. Accuracy and Stream are disclosed honestly as different
implementations. The development-number prohibition is satisfied.

**Remaining Weaknesses**

1. **The simplified method now misstates the evaluated Accuracy execution
   order.** The recorded chain is PromptStereo → SIFT-CGM → frozen BiDA8 →
   ESC, but the revision calls PromptStereo/BiDA8 the dense prior and applies
   CGM afterward.

   **Minimum fix:** Restore the exact evaluated order in the equation, Fig. 2,
   method prose, and configuration table: dense PromptStereo → CGM fusion →
   frozen BiDA8 refinement → ESC.

2. **Only ESC has controlled test evidence; CGM still lacks isolated reported
   evidence.** Accuracy versus SAV changes the prior, CGM, BiDA8, and ESC.
   Fig. 1 is complete-system behavior, not direct temporal evidence for CGM.

   **Minimum fix:** State that the final system improves SAV and that the
   matched test pair isolates ESC. Describe CGM as the derived temporal
   mechanism without causal quantitative attribution.

3. **Stream/runtime still competes with the primary story.** Its two-clip FPS
   appears in the abstract, contribution list, main experiments, and
   conclusion despite Stream omitting ESC and using a different prior.

   **Minimum fix:** Move the causal deployment profile entirely to the
   appendix. Mention Stream once in the main method disclosure and once in
   discussion. Remove FPS from the abstract and contribution bullet.

4. **The ESC-to-DTCE explanation overclaims the mathematics.** A clip-constant
   disparity scale avoids an extra frame-varying scale term, but depth DTCE is
   not mathematically invariant to that scale.

   **Minimum fix:** Say DTCE is unchanged at reported precision and that ESC
   introduces no frame-dependent scale term.

5. **The appendix visuals remain denser than necessary.** The d8k1 page claims
   recovery throughout although frame 0 slightly loses, and the two atlas
   pages repeat seven method rows.

   **Minimum fix:** Consolidate them into one appendix figure with d8k1 and
   d9k1, frames 6/12/19, and only GT, SAV, Accuracy, and matched errors.

6. **The compiled layout is not submission-ready.** Main page 5 is badly
   unbalanced, appendix page 10 is mostly blank, and page 11 is blank.

   **Minimum fix:** Balance the final main-page columns, place appendix tables
   with surrounding text, and remove the trailing blank page.

**Inventory Decision**

- Keep main Fig. 1.
- Keep main Fig. 2 after restoring the true execution order.
- Keep main Tables I and II; Table II exposes both wins and regressions.
- Keep appendix Tables III--V and reflow them.
- Keep runtime only in the appendix.
- Consolidate the two appendix atlases into one compact figure.

After these edits, the presentation can plausibly reach READY without new
experiments.

</details>

### Actions Taken

- Restored the exact Accuracy chain in the equations, prose, method figure,
  implementation disclosure, and appendix configuration table:
  PromptStereo → SIFT-CGM → frozen BiDA8 → ESC.
- Restricted causal test attribution to the controlled Accuracy-without-ESC
  versus Accuracy pair. The d8k2 sequence is described as qualitative
  complete-system behavior.
- Removed Stream FPS from the abstract, contributions, main experiment section,
  and conclusion. Runtime remains an appendix-only deployment disclosure.
- Corrected the DTCE statement: it is unchanged at reported precision, while
  clip-constant ESC adds no frame-dependent scale term.
- Replaced two seven-row atlas pages with one selected d8k1/d9k1 comparison at
  frames 6, 12, and 19, showing only GT, SAV, Accuracy, and matched error maps.
- Combined the selected figure and appendix text, replaced the isolated two-row
  runtime table with a quantitative sentence, and scoped column balancing to
  the main paper only.
- Removed the final meta-writing reference to bar and line plots.

### Results

- Final PDF: 8 pages total: 5 pages main paper, 1 reference page, and 2 appendix
  pages. There are no trailing blank pages.
- Main Table I contains complete EPE, Bad2, depth MAE, and DTCE for all methods,
  with no sparse FPS column.
- The only datasets6--7 occurrence is the nonnumeric development-role entry in
  the reproducibility appendix; no datasets6--7 metric or d6/d7 clip result is
  reported.
- The selected qualitative figure uses fixed per-clip ROIs, common scales, raw
  disparities, and matched error maps; every displayed frame improves in
  full-frame EPE.
- LaTeX compiles successfully. The remaining balance-package warning is
  cosmetic; the compiled fifth page is visually balanced, and balancing is
  disabled before references and appendices.

### Status

The auto-review loop terminates at Round 2 because score 6/10 with verdict
ALMOST satisfies the configured stopping rule. All six minimum edits from the
review were implemented and visually verified in the compiled PDF.

## Final Summary

The paper is no longer an experiment diary. Its primary claim is a single
endoscopic stereo-video correction principle: the same pre-rectified binocular
RGB stream supplies sparse epipolar gauge and temporal geometric transport for
a strong frozen stereo prior. Accuracy is the headline result; Stream is a
separately disclosed causal realization. The main evidence is confined to
SCARED datasets8--9 and reports a complete baseline table, per-clip wins and
regressions, a controlled ESC pair, and two compact video comparisons.

## Method Description

MacroStereo-Accuracy first predicts dense pixel disparity with frozen
PromptStereo. SIFT correspondences lift the anchor in a canonical projective
gauge, estimate RGB-only inter-frame motion with PnP, and transport visible
anchor geometry through a z-buffer; CGM fuses this transport with current
disparity. Frozen BiDA8 then refines the complete clip. Finally, ESC estimates
one robust positive disparity scale from rectified left-right RGB matches and
applies it uniformly to the clip. Inference consumes only pre-rectified stereo
RGB; metric depth conversion uses rig calibration only in the common evaluator.

## Result-to-Claim Gate (2026-08-05T21:23:13+08:00)

- Verdict: `partial`; confidence: `high`.
- Supported: the complete SCARED datasets8--9 system result, six of eight EPE
  wins, eight of eight DTCE wins, and the isolated ESC improvement.
- Not isolated: the individual CGM and BiDA8 contributions.
- Not established: cross-camera generalization, long-video robustness,
  clinical performance, all-clip Stream real-time behavior, or Accuracy
  runtime.
- Final paper edits: disclosed post-hoc qualitative selection, replaced broad
  endoscopy claims with the measured SCARED scope, used absolute pixel
  disparity terminology, removed unmeasured boundary attribution, and changed
  untested anchor-renewal and GPU-frontend statements to future directions.
- Next evidence priority: frozen PromptStereo and PromptStereo+CGM rows under
  the locked protocol, then an unchanged external endoscopic-video evaluation.
