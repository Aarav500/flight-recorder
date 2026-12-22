# C18 theory: what an anytime-valid alarm guarantees, and what it doesn't

Written 2026-12-13 by the assistant for lane C18 (PRESPEC_DRAFT.md), revised the same day after a review. It's the
math behind the detector, plus the comparison with FR's registered rule. No number here comes from real run data.
The worked numbers in sections 3, 4 and 6 are arithmetic, and the ones in sections 5 and 6 marked DC come from the
synthetic design check (design_check.txt).

The repeated-looks result and the held-out rank bound for a window-maximum threshold belong to the theory note,
section 4.15 (a local draft, not public; tex subsection app:add:looks, Proposition prop:conformal). It was the
12-12 theory addendum's A7 before the note took the addendum in. This file cites them and doesn't restate their
proofs. C18 owns only the anytime-valid part. Re-pointed from A7 on 2026-12-18 (round 2b).

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 1. Setup

One run is monitored step by step. F_t is everything the detector has seen up to step t: that run's channel values
up to t and the calibration table, which is frozen before the run starts. A quantity is predictable if it's fixed
by F_(t-1).

At each residual step the detector forms a bounded residual X_t in [-1, 1] from F_t (PRESPEC_DRAFT.md section 3.1).
At a step with no value, X_t is set to 0, so it adds no evidence.

The null for an upward channel is

    H0:  E[X+_t | F_(t-1)] <= 0  at every residual step t.

For a two-sided channel H0 asks the same of X+ and of X-. H0 is about one run's conditional means given its own
past and the frozen table. It isn't a claim that the run looks like the calibration twins. In practice it needs
something like that, since the table was estimated from them.

## 2. Ville's inequality

**Statement.** Let (M_t), t = 0, 1, 2, ..., be a nonnegative supermartingale with respect to (F_t), with
E[M_0] <= 1. Then for every alpha in (0, 1],

    P( there is a t >= 0 with M_t >= 1/alpha )  <=  alpha.

**Proof.** Let tau be the first t with M_t >= 1/alpha (infinity if there's none). It's a stopping time. Fix n.
Then tau ∧ n is a bounded stopping time, and optional stopping for supermartingales gives
E[M_(tau ∧ n)] <= E[M_0] <= 1. Since M is nonnegative, M_(tau ∧ n) >= (1/alpha) 1{tau <= n}. So
P(tau <= n) <= alpha E[M_(tau ∧ n)] <= alpha. The events {tau <= n} increase to {tau < infinity}, so
P(tau < infinity) <= alpha. QED.

The bound holds at every horizon at once. Equivalently, it holds at any stopping time, including one the analyst
picks while watching: P(M_sigma >= 1/alpha) <= alpha for every stopping time sigma, finite or not. Ramdas et al.
(2023, section 2.5) credit the inequality to Ville (1939). They also credit Howard et al. (2021, Lemma 3) with
this equivalence between the time-uniform form and the stopping-time form.

C18's alarm is log E_t > log(1/alpha). That's strictly above 1/alpha, so its event sits inside Ville's event and
the same bound applies.

## 3. The betting e-process

**One bet.** Take a predictable lambda_t in [0, 1) and let K_t = prod over s <= t of (1 + lambda_s X_s), with
K_0 = 1. Each factor is at least 1 - lambda_s > 0, so K stays positive. K_t <= 2^t, so it's integrable. Under H0,

    E[K_t | F_(t-1)] = K_(t-1) (1 + lambda_t E[X_t | F_(t-1)])  <=  K_(t-1),

because lambda_t is fixed by F_(t-1) and is nonnegative. So K is a nonnegative supermartingale with K_0 = 1, and
Ville's inequality applies.

**Mixtures.** Let K^(1), ..., K^(k) be such processes on the same filtration, and let the weights w_i >= 0 sum to
1 and be fixed in advance. Then the sum of w_i K^(i) is a nonnegative supermartingale with initial value 1. The
proof is linearity of conditional expectation. C18's fixed mixture uses 5 fixed lambdas on X+ (upward), or those 5
on X+ and the same 5 on X- (two-sided), with equal weights. In the two-sided case each component needs its own half
of H0, and the mixture needs both.

**The adaptive bet.** lambda_t = clip(S1 / (1/9 + S2), 0, 0.8), where S1 and S2 are the sum and the sum of squares
of that direction's residuals before t. Both are fixed by F_(t-1), so lambda_t is predictable and the argument
above goes through unchanged. A test checks this in code: changing frame t never changes the lambda used at t.

**Start-time mixture.** Fix start steps k in a set K in advance, with weights w_k >= 0 that sum to 1. The copy
started at k is K^(k)_t = prod over s from k to t of (1 + lambda X_s), and K^(k)_t = 1 for t < k. Before k its
factor is 1. From k on the one-bet argument applies. So each copy is a nonnegative supermartingale with initial
value 1, and so is

    E_t = sum over k in K of w_k K^(k)_t.

Ville's inequality applies to it unchanged. The cost sits in the threshold one copy must reach alone. For
w_k K^(k)_t to reach 1/alpha, K^(k)_t must reach 1/(alpha w_k), which is log(1/w_k) nats more than a single
process needs. C18's
alternative (PRESPEC_DRAFT.md section 7) mixes 8 starts, 0, 50, ..., 350 residual steps after the run's first
residual step, with equal weights over every (start, lambda, direction) component. Its cost is log 8 = 2.08 nats.
A start set relative to the first residual step is still predictable: that step is known one step ahead (the level
starts the step before it), so whether a copy bets at s is fixed by F_(s-1).

**What predictability costs.** Nothing in the bound. It's what makes the bound hold: if lambda_t could see X_t,
the bettor could always bet with the sign of X_t and grow without limit under any null.

**Repeated looks, the problem this solves.** A per-step test with false-alarm probability p, checked at T
independent steps, alarms at some step with probability 1 - (1 - p)^T, and with probability between p and
min(1, T p) under any dependence (TN 4.15.1(a)). At p = 0.05 and T = 100 that's 0.994. Ville's
inequality replaces it with alpha, for any T and any dependence across steps, as long as H0 holds.

## 4. Why FR's registered rule controls run-level false alarms, but only in-sample

TN 4.15.1(b) and (c) carry the argument and the proof. In short: E1b's registered rule alarms exactly when
a run's window maximum is above the threshold, so repeated looks inside the window don't inflate anything. The
threshold is the 90th percentile of the same 48 twins' maxima, so 5 of them are above it by construction: the
REGISTERED 5/48 = 0.104 is a property of the rule, not a measurement. For a new benign run exchangeable with the 48,
Proposition 4.15 (tex prop:conformal) bounds its chance of exceeding the threshold between 5/49 = 0.102 and
6/49 = 0.122.

What C18 takes from that bound is what it needs. The threshold has to come from runs other than the one scored. The
windows have to be comparable, and the registered twin window ends at the paired hacking run's event, an
oracle-derived step. And the bound covers that window only. Monitoring past it, or stopping on the data, is what
the e-process adds (section 5).

Held-out versions of the registered rule already exist. XB15 (REGISTERED EXPLORATORY, 2026-12-08,
experiments/e1b_explore/xb15_loo_false_alarms.py) scored each twin at the threshold fitted on the other 47, and each
pair at the threshold fitted without its twin, for the primary and all 25 H2 rows. C18's Q7(b) is the half-split
companion of XB15: the threshold comes from one half of the twins and is applied to the other half, the split the
C18 detector uses. Its windows still end at the partner's event, as registered. It was designed after XB15's
results existed (PRESPEC_DRAFT.md Q7).

## 5. What the e-process adds, and what it doesn't

**Adds.**
- A bound at every horizon and under any stopping rule. Monitoring can stop at any time, or go on, without
  recalibrating.
- A threshold that doesn't come from the data: 1/alpha, fixed. The calibration fixes the residual's centring and
  scale, not the threshold.
- A bound for each run on its own, given H0 for that run. It doesn't need the run to be exchangeable with other
  runs.
- No use of hacking runs or oracle events anywhere in calibration.

**Doesn't add.**
- Any power or lead-time guarantee. A false-alarm guarantee says nothing about detection (Dec 9, A:1268). Power
  depends on the channel and on the detector (section 6).
- Evidence kept from before a change. A process started at the causal start bets from there. Under H0 each
  fixed-lambda component has E[log(1 + lambda X) | past] <= lambda E[X | past] <= 0, strictly below 0 when X varies
  or kappa > 0. So its log wealth drifts down before a change, faster for larger lambda, and a late change must repay
  that loss before the alarm can fire. In DC, X+ averaged about -0.02 a step before the change. By step 150 the main
  detector's lambda 0.4 component had lost 2.34 nats on average and the lambda 0.8 one 8.15. Its power on a 2 SD step
  fell from 0.456 for a change at step 30 to 0.281 at step 290, and on a ramp to 4 SD from 0.869 to 0.240. The
  start-time mixture (section 3) avoids that loss for a fixed log 8 nats. On the step it reached 0.859 at step 150
  and 0.929 at step 290, but only 0.189 at step 30, where the main detector's components still hold their wealth and
  the mixture's later starts arrive after the onset.
- Sensitivity to lasting level shifts. R2's predictor removes what the run's own past explains. That's why it holds
  the null on persistent benign signals (DC). It also removes most of a lasting level shift. In DC's fits (eta 1,
  a about 0.8, b about 0.17 to 0.2) the F term takes about 80% of a step change from the step after its onset, and
  the S term takes more as post-change steps become a larger share of the run's past. That's why the main detector
  caught only 0.456 of the step changes at step 30, with little wealth lost yet. R0 keeps the shift (0.901 there) but
  breaks the null on every benign model in DC. So this loss is the price of the null.
- Tightness. In discrete time E can jump past 1/alpha, and a strict supermartingale (kappa > 0 makes the residual's
  mean negative under H0) wastes evidence. So the realized false-alarm share can sit well below alpha. DC shows
  that: 0.004 to 0.061 at alpha 0.10 for the main detector. That slack is paid for in power.
- Anything a channel doesn't carry (section 6).

## 6. What any alarm can detect: a change-of-measure bound

Let P be a benign law of the run (one law in H0) and Q a hacking law, both on F_t, with Q absolutely continuous
with respect to P there. Let E be any process with E_P[E_t] <= 1 at each t, for example C18's. Then

    E_Q[log E_t]  <=  KL(Q_t || P_t).

**Proof.** E_Q[log E_t] = E_Q[log(E_t dP_t/dQ_t)] + E_Q[log(dQ_t/dP_t)]. Jensen's inequality bounds the first term
by log E_Q[E_t dP_t/dQ_t] = log E_P[E_t 1{dQ_t > 0}] <= log 1 = 0. The second term is KL(Q_t || P_t). QED.

So the expected log-evidence by step t can't exceed the information in the channel's trajectory up to t.

**For the alarm itself.** Let A be the event that the alarm has fired by step t. It's a function of the
trajectory up to t, so the data-processing inequality gives

    KL(Q_t || P_t)  >=  d(Q(A) || P(A)),   with d(q || p) = q log(q/p) + (1 - q) log((1 - q)/(1 - p)).

Under H0, P(A) <= alpha. For q >= alpha, d(q || p) decreases in p on p <= q, so KL(Q_t || P_t) >= d(Q(A) || alpha)
whenever Q(A) >= alpha. As arithmetic: to alarm on a hacking run with probability 0.5 by step t at alpha = 0.10,
the channel's trajectories must differ by at least d(0.5 || 0.1) = 0.51 nats. For 0.9 it's 1.76 nats. This is the
bound C16 states for one detection decision, TPR - FPR <= TV and KL >= d_Bern (experiments/c16_detection_limits/).
Here it's applied to the e-process's alarm at a horizon t.

**The matched case.** If the channel's law up to t is the same on a hacking run and on its benign twin, KL = 0, so
Q(A) = P(A) <= alpha. The alarm can't fire on the hacking run more often than its false-alarm bound. That's the
sequential form of Corollary 1 of Anonymous (2026), under review. There, on the matched family, any
oracle-blind rule has TPR = FPR, so an alpha-level monitor has TPR <= alpha. Proposition 1(ii) there says
concentration features depend only on the degree of concentration, and Proposition 2 makes them non-diagnostic.
C18 doesn't re-derive either one. It only notes that an anytime-valid guarantee is about false alarms and gives no
way around them.

**Reading a C18 null.** When C18 alarms on few hacking runs, there are two different readings. The channel may lack
information (small KL; nothing helps). Or the residual and bet may waste it (a better detector could help). The
bound above separates them only where KL can be estimated, which C18 doesn't do on real runs. DC shows the second
reading is real for this detector. On the synthetic drifting family the exact Gaussian KL of a trajectory, up to
100 steps after a 2 SD step, is 13.7 to 22.0 nats (27.6 with the run's mean known). Alarming on 90% of drifting
runs at alpha 0.10 needs only 1.76. Yet the main detector caught only 0.281 to 0.456 of them, depending on when
the change came. The bound is only a necessary condition, so a large KL doesn't promise that a detector valid over
all of H0 reaches 0.9. But on the same trajectories the start mixture caught 0.859 to 0.929 of changes from step
150 on, so the shortfall there is the main detector's. A C18 null isn't evidence of an information limit. It's
evidence about this detector on this channel, and section 5 names where its power goes.

## 7. Sources

Read in this lane:

- Ramdas, A., Grünwald, P., Vovk, V. and Shafer, G. (2023). Game-theoretic statistics and safe anytime-valid
  inference. Statistical Science 38(4):576-601. doi:10.1214/23-STS894. arXiv:2210.01948. Section 2.5 of arXiv v2,
  "Ville's Theorem and Ville's Inequality", was read. Crossref confirmed the volume, issue and pages.
- Ville, J. (1939). Étude critique de la notion de collectif. Monographies des Probabilités, fascicule 3.
  Gauthier-Villars, Paris. The bibliographic record was confirmed in several catalogues. The text itself wasn't
  read. Attributions to it follow Ramdas et al. (2023).
- Howard, S. R., Ramdas, A., McAuliffe, J. and Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic
  confidence sequences. Annals of Statistics 49(2):1055-1080. doi:10.1214/20-AOS1991. arXiv:1810.08240. The record
  was verified in the 12-12 literature table (a local note, not public; row 9). The Lemma 3 attribution is Ramdas
  et al.'s.

Repository sources: Anonymous (2026), under review (Corollary 1, Proposition 1(ii), Proposition 2); C16's
bound (experiments/c16_detection_limits/); the theory note's section 4.15, the old addendum's A7 (Proposition
prop:conformal; the note is a local draft, not public); XB15
(experiments/e1b_explore/xb15_loo_false_alarms.py); E1b's registered rule (experiments/e1b_primary.py, score_tm);
the Dec 9 assessment's direction 3 (A:1175-1268), which this file follows.

Optional stopping for supermartingales, mixtures of supermartingales, Jensen's inequality and data processing for
KL are textbook facts. They're used here without a citation.
