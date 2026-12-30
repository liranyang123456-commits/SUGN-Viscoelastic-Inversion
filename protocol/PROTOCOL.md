# New-model study: pre-registered evaluation protocol

Frozen 2026-12-27, before any new model, baseline or test result exists. Changes after this point are
appended as dated amendments with a reason; nothing above the amendment line is edited.

## 1. Data
- Simulator: media_v14/simulate.py under band_env (supports: base clamp, 2 mm band). Unchanged code.
- Training pool: surfaces 0-255 (existing) plus 256-1023 (new), 4 conditions each (common.specs).
  Validation: surfaces 10000-10031 (existing), 128 conditions. Every learned method, ours and baselines,
  gets the same training and validation data.
- Old test set (surfaces 20000-20039): already unblinded. It may be reported as a secondary,
  non-blind result only; no decision is taken on it.
- NEW blind test set: surfaces 21000-21039 x 6 patterns x 2 thicknesses x 2 supports = 960 conditions.
  Patterns "nested" and "weak" stay out of training. Generated once, before model development ends;
  no code reads its reference files until all predictions are sealed (SHA-256) in new_model/eval/.

## 2. Methods
- Ours: designed and tuned on validation only. Seeds 11, 23, 37. The final configuration is fixed in
  new_model/models/frozen.json before prediction.
- Baselines: (a) the 14 estimators of the current manuscript, retrained on the same enlarged training pool
  with their archived recipes; (b) published methods run from their official public code, adapted only at the
  input/output layer; every adaptation is listed. A published method without usable public code is
  not called "official".
- Hyperparameters of every method are chosen on validation with the same budget rule (documented per method).

## 3. Metrics (per condition, then mean over conditions; inference by whole-surface bootstrap, 20,000 resamples)
- Primary: A_E = mean |E_hat/E - 1| (%), A_eta = mean |eta_hat/eta - 1| (%), over the 72 patches.
- Secondary: interface F1 and edge false positives; held-out load error against the independent P2 reference
  Y* and its scale-free version D_sf; results per pattern, support and thickness; unseen patterns separately.
- "Ours beats baseline B" means: the 95% paired surface-bootstrap interval of (A_B - A_ours) excludes 0 for
  BOTH A_E and A_eta on the new blind test set. Otherwise the result is reported as a tie or a loss.

## 4. Reporting
All methods and all results on the new blind test set are reported, including losses.

---
## Amendment 1 (2026-12-27, before any prediction on the new test set)
- Final KUGN configuration fixed in models/frozen.json (h 128, K 8, weight decay 0.03; lowest validation objective of three
  candidates trained on 1024 surfaces).
- Published-method baselines from official code: FNO and TFNO from the official neuraloperator library (v2.0.0), adapter as
  described in baselines.py; architecture and width chosen on validation (5 candidates at 256 surfaces).
- Learned Primal-Dual (Adler & Oektem 2018) is not included as an official baseline: its public code needs TensorFlow 1 and ODL,
  which do not run in this environment.
- Old test set (20000-20039) is not scored for any new model before the new test set is scored.

## Amendment 2 (2026-12-27, after the blind test of 21000-21039 was scored)
Reason: on 21000-21039 KUGN tied the official TFNO overall and lost to TFNO, FNO, graph and graph_fem on the
unseen patterns (nested, weak). That test set is now unblinded and is used for no further decision. Round 2:
- Training pool, ALL learned methods (KUGN, official FNO/TFNO, the 7 network arms, disp_dnn): surfaces 0-1023 as
  before, plus surfaces 1024-2047 with domain-randomized patterns rf2/rf3/rf4 (new_model/shapes_ext.py: quantile
  thresholds of a smooth random Fourier field, 2-4 classes, wide and low-contrast material draws) and one original
  seen family per surface; 4 conditions per surface (shapes_ext.tasks). The nested and weak generators are never
  called for training or validation. Low-contrast material sets do occur in rf2-rf4; this is stated in the paper.
- Validation: 10000-10031 (as before) plus 10032-10063 under shapes_ext.tasks; selection objective over both.
- New blind test set: surfaces 22000-22039, common.specs (6 original patterns x 4 cells = 960 conditions),
  generated now, before any round-2 model or baseline is trained; same sealing, scoring and "beats" rule as sec. 3.
- Model changes for round 2 are decided on validation only and frozen in models2/frozen.json before prediction.
- Round-1 results (21000-21039) are reported unchanged alongside round 2.

## Amendment 3 (2026-12-28): validation-only ablations (post hoc, after round-2 unblinding)

Purpose: attribute the KUGN design choices. These runs are descriptive only and never touch a test surface
(21000-21039 or 22000-22039). No verdict, model choice or test-set number is changed by them; the frozen
round-2 model (models2/frozen.json) stays the reported model.

- Base recipe: c_d3w2 (h128, K8, dropout 0.3, wd 0.2, lr 2e-3, one-cycle, 80 epochs, batch 64), r2 pool,
  seed 11. Metric: the same validation objective (mean |log E ratio| + mean |log eta ratio| over 256 conditions),
  also split into the original 128 (obj_old) and randomized 128 (obj_ext), plus A_E and A_eta. Best epoch as in training.
- Variants (one switch each):
  A1 nodir      damped Gauss-Newton direction channels set to zero
  A2 nograd     scaled-gradient channel set to zero
  A3 nodir+nograd  no misfit information inside the unroll (graph network on features only)
  A4 onelam     single damping level (lambda init 0.3) instead of three
  A5 noglobal   global mean token removed from every block
  A6 finalonly  loss on the last iterate only (no deep supervision)
  A7 origonly   trained on the 4096 original-pool conditions only (160 epochs = same optimizer steps)
  K4            K = 4 unrolled steps
  Already available from round-2 selection: c_base (no dropout, wd 0.03), c_d1, c_d2w1 (regularization).
- Seed noise reference: c_d3w2 seeds 11/23/37 = 0.20598 / 0.20595 / 0.20508 (spread 0.0009).
  A difference below ~0.002 is reported as within seed noise.

## Amendment 4 (2026-12-29): round 3, written before the new test set is generated and before any round-3 training

Reason: after round 2 (22000-22039, now unblinded) two confounds remain: (i) capacity, since the graph baseline
has 39,866 weights and SUGN 1,879,835; (ii) tuning budget, since SUGN had 6 candidates and FNO/TFNO 4.
Rounds 1 and 2 stay reported unchanged. Nothing below changes the frozen SUGN (models2/frozen.json, runs2/c_d3w2).

Test set T3: surfaces 23000-23039, common.specs (6 original patterns x 4 cells = 960 conditions), generated
right after this amendment is hashed; file hashes in eval3/TESTSET_r3.sha256. No model, candidate or seed
below is chosen with T3. Same sealing, scoring, metrics (A_E, A_eta over all 72 patches) and "beats" rule as
sec. 3 (95% paired whole-surface bootstrap, 20,000 resamples, CI of A_base - A_ours excludes 0 for both A_E and A_eta).

Primary verdict (T3): frozen SUGN (seeds 11/23/37, geometric mean) against every baseline:
- the 16 round-2 baselines with their frozen round-2 models / settings (no retraining);
- graph_wide (new): the graph-network arm of the earlier study (network14 layer: [z, Az, mean] -> fc -> LayerNorm,
  same inputs X, same regularized start r, same 0.84 tanh output bound and clamp, same 'graph' loss) scaled to
  ~1.9M weights, with dropout inside each layer. Trained on the r2 pool with SUGN's optimizer recipe (AdamW,
  one-cycle lr 2e-3, 10% warm-up, 80 epochs, batch 64, clip 2). 6 candidates, same count as SUGN:
  {4 layers h=344, 8 layers h=244} x {(dropout 0, wd 0.03), (0.2, 0.1), (0.3, 0.2)}. Selection: lowest seed-11
  validation objective (256 conditions); the winner is then trained with seeds 23 and 37.
- fno_official / tfno_official re-selected from 6 candidates each: the 4 round-2 candidates plus
  (h128, wd 0.2) and (h192, wd 0.2), same 120-epoch recipe. Lowest seed-11 validation objective wins; if the
  winner changes, it is trained with seeds 23/37 and replaces the round-2 setting in the primary verdict
  (the round-2 setting is then reported as a secondary row).
Selections are frozen in models3/frozen.json before any T3 prediction.

Secondary analyses (descriptive or secondary verdicts; none can change the primary verdict):
S1 SUGN-lite = runs2/abl_nodir (seeds 11/23/37, already trained, no Gauss-Newton solves). Pre-specified without
   selection. Verdicts against all baselines and the paired difference to SUGN are reported, plus wall time.
S2 Out-of-distribution arm, pool r3 = r2 + surfaces 2048-3071 + validation 10064-10095 with new nested-like
   families rfn3 / rfn4 (shapes_ext.py: 3 or 4 concentric classes from thresholds of a circular distance
   perturbed by a random Fourier field; random centre, no ellipse, no _level, no border rule; rf-style
   wide/low-contrast materials, permuted). 4 conditions per surface: rfn3, rfn4, one of rf2/rf3/rf4 and one seen
   original family in rotation. The nested and weak generators are still never called for training.
   Retrained on r3 with their frozen recipes, seeds 11/23/37: SUGN (c_d3w2), SUGN-lite, graph_wide (r2 winner),
   fno_official and tfno_official (primary settings). Expected (stated now): on r3 the nested pattern becomes
   near-seen and its error falls for all networks; weak stays unseen. Reported per family on T3; the r3 models
   are never mixed into the primary verdict.
S3 Ensemble uncertainty: two more SUGN seeds (51, 67) on r2 with c_d3w2. Per condition, sigma = mean over
   patches of the across-seed standard deviation of log E and log eta (5 seeds). Reported: Spearman rho between
   sigma and the condition error of the 5-seed geometric mean; selective error at 50/80/90% coverage
   (keeping the lowest-sigma conditions); patchwise coverage of mean +/- 1.96 sigma intervals for log E.
   The 5-seed ensemble accuracy is reported as a secondary row; the primary SUGN stays the 3-seed model.
S4 Response-space metrics against a converged reference Y*: P2 n=12 forward solve with the true continuous
   material (hstudy level P2-12t, map truth_cont) for all 960 T3 conditions. For each method's stored 13-node
   F6 prediction y: D = 100 ||y - Y*|| / ||Y*|| and D_sf = 100 ||c y - Y*|| / ||Y*|| with the optimal scalar
   c = <y, Y*> / <y, y>. Same paired bootstrap; reported as secondary.
