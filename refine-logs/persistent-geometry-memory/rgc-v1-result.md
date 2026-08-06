# RGC-v1 result: route closed

The restricted RGC selector was trained for 120 epochs with seed 0 on the 24
d1--d7 EndoDAV training videos and evaluated on the three d1--d7 validation
videos. Datasets8--9 were not read.

The frozen PPMStereo anchor obtains 5.49952 coarse-grid EPE. The best matched
node-only, forward, bidirectional, and shuffled-message models obtain 5.50828,
5.52726, 5.53565, and 5.51504 EPE respectively. In every trained variant,
harmful candidate switches outnumber beneficial switches. The best
bidirectional model has 0.0321% beneficial versus 0.1961% harmful switches and
does not beat the shuffled-message control. A globally calibrated reversal
threshold improves EPE by only 0.00012 px through two selected pixels while
worsening Bad2.

The result falsifies the claim that the cached scalar observation and
stereo-transport evidence can identify useful raw counterfactuals. RGC-v1 is
closed as a paper mechanism; its oracle remains diagnostic only.

The next representation-level pilot preserves the released PPMStereo
correlation and adds a zero-initialized invariant residual geometry volume.
Only three signed evidence gates are trained, so step 0 is exactly the released
model and any gain can be attributed to the added correlation evidence.
