"""Before training: is the reward's best policy the cheapest on-time policy, for the
mean-action trips PPO is tested on AND for the sampled trips it trains on?

Every trip is driven only through NeTrainSimEnv.step(), so the target semantics, the
smoothness charge, the terminal handling and the reward are the env's own. A subclass
(recorder.RecordingEnv) keeps, per 15-s decision, the energy consumed, the
behind-schedule fraction, the overspeed, the late seconds and the target change. The
reward is linear in their sums, so each trip stores them (undiscounted and at
DISCOUNT, PPO's per-decision discount) and is rescored at any weights (scoring).
Self-check: rescoring a trip at the env's own weights must give the env's episode
reward (gamma 1) and the discounted sum of step()'s rewards (DISCOUNT) to 1e-6, or the
run stops.

Candidates per trip (candidates):
  - constant targets a on a 1 % grid, mean action (default 0.30-1.00);
  - sampled constant means from 0.03 below the cheapest on-time constant up to 1.00,
    plus 1.02, 1.05, 1.10 (the policy's mean is unbounded; a sample is clipped) and
    MU_INIT_A +/- 0.02. PPO-exact: raw = clip(N(2 mu - 1, 2 sigma), -1, 1),
    a = (raw + 1) / 2, a fresh draw every decision, the same seeds for every mean
    (paired), sigma = SIGMA_INIT_A;
  - the reference profiles in reference_profiles.json, mean action and sampled;
  - optionally a checkpoint (--checkpoint), mean action and sampled (its own sigma).

Tests (tests), on the discounted reward at the current weights (what PPO maximises).
E* = least energy of any on-time mean-action candidate; J_d = mean-action reward,
J_s = mean sampled reward over the seeds.
  T1 the argmax of J_d is on time and uses at most 1 kWh more than E*
  T2 the argmax of J_s has an on-time mean-action trip at most 2 kWh above E* (the
     time margin sampling noise forces)
  T3 table: the J_d and J_s picks and their energy gaps for W_PACE 0 ... 20, late
     picks marked
  T4 the noise cost does not depend on the mean: OLS slope of J_s - J_d against the
     constant mean within +/-1 reward per 0.01, over the means below 1.00 whose trips
     are all on time (the slope over all means is printed for information)
  T5 no trap: from the argmax of J_s up to 1.10, J_s never rises above its lowest
     value at a smaller mean by more than 2 paired standard errors AND the reward of
     1 kWh (W_ENERGY, T1's tolerance)
  T6 the constants rank the same way in both views: Spearman(J_d, J_s) >= 0.95
  T7 at the starting mean MU_INIT_A the paired J_s slope (+/-0.02) points toward the
     cheapest on-time constant
The policy-gradient signal-to-noise test is not computed: it needs a fitted critic.

Measured 2026-11-28 (floor semantics, W_PACE 0, sigma_a 0.02), all tests PASS.
Forward, full default (476 trips, about 2 min on 6 workers): E* = 717.97 kWh (profile
sections_least_kwh, 7,680 s), also the argmax of J_d; the argmax of J_s is the
sections_60s_margin profile, 719.24 kWh (+1.27: sections_least_kwh was late in 9/10
sampled trips); cheapest on-time constant 0.72 = 768.27 kWh, 7,660 s, also the best
sampled constant; noise cost 4-11 kWh on the on-time constants below 1.00, 14-17 on the
profiles; T4 slope +0.13 per 0.01 (-0.46 over all 35 means), T6 Spearman 0.999, T7
-73.6 +/- 2.0 from 0.83 to 0.87. From W_PACE 0.5 up the reward picks the
pace-feasible profile (+17.56 kWh). Return, full default (704 trips): E* = 124.00 kWh
(tenths_least_kwh, 7,560 s), the argmax of J_d; the argmax of J_s is
tenths_30s_margin, 124.80 kWh (+0.81); cheapest on-time constant 0.47 = 133.20 kWh,
7,546 s; T4 -0.29, T6 1.000, T7 -73.4 +/- 3.5 from 0.73 to 0.77. Both trips: 1,180
trips in about 5 min on 6 workers; --quick: 156 trips, 40 s. Under the first run's
settings ("target" semantics, W_PACE 20, start 0.95), --quick forward FAILS T4 (+1.58),
T5 (J_s rises 103.9 +/- 7.1 from 0.97 to 1.05: the trap that run drifted into) and T6
(0.656).
"""
