# Round 2 Result: IGEV Posterior Evidence

On d7k3, standalone IGEV reaches 5.8370 EPE and its classifier posterior top-8
oracle reaches 3.9545. Adding SAV and IGEV final predictions to the candidate
set gives a 2.1192 oracle. Useful modes therefore exist.

The modes are not deployably identifiable:

- low entropy AUC for IGEV beating SAV is 0.448;
- posterior margin AUC is 0.463;
- choosing the posterior candidate nearest SAV gives 6.4386 EPE;
- choosing the candidate nearest IGEV gives 6.4486 EPE;
- a posterior MAP decoder using SAV temporal increments gives 6.6249 EPE at
  its best tested weight.

On ordinary d6k1, the corresponding temporal decoder worsens 0.6016 IGEV EPE
to 1.9764. The IGEV single-disparity, static-confidence, nearest-prior, and
hand-designed temporal-posterior routes are closed. Oracle coverage is not a
result and does not authorize a claim.
