CONFIG = {
    "DATA": {
        "forward_fill": True,
        "drop_na_after_ffill": True,
        # Build episodes only for GENUINELY-active (pair, day) selections, using
        # the raw (non-forward-filled) `beta`. The dataset is a rolling top-K
        # cointegrated-pair selection (<=5 active pairs/day, rotating daily); the
        # forward-filled validity path instead marks every pair active forever,
        # inflating episodes ~12x with stale, frozen-feature pair-days. True =>
        # ~real active episodes (e.g. ~299 in the 2-month test window) and much
        # smaller, cleaner tensors. False => legacy all-pairs-every-day behaviour.
        # Changing this auto-invalidates the tensor cache (config hash) -> rebuild.
        "active_selection_only": True,
        # Min fraction of a window the raw beta must be present for the pair to
        # count as active. Selection is day-aligned here (coverage is 0 or 1.0),
        # so ~0.99 reproduces it exactly; lower it to admit partial-day actives.
        "active_min_coverage": 0.99,
        # ----- Outlier (pair, day) blocking -----
        # When True, any (pair, interval) segment containing a glitch-scale bar
        # (|log-return| on either leg > outlier_threshold) is DROPPED from both
        # training and testing, so episodes never start in it and it is never
        # backtested. This removes data glitches (e.g. ARB_WLD swinging ±38%/bar)
        # that otherwise distort equity curves and metrics — especially at 1m,
        # where hundreds of clipped glitch bars compound. False => keep all
        # segments (relying only on the env's per-step return_clip). The threshold
        # is on the RAW per-bar log return, independent of frequency.
        "exclude_outliers": True,
        "outlier_threshold": 0.15,
        "cache_data": True,
        "cache_dir": "./data_cache",
        "timestamp_format": "%Y-%m-%d %H:%M:%S",
        "asset_price_format": "{ASSET}_{FEATURE}",
        "pair_feature_format": "{ASSET1}_{ASSET2}_{FEATURE}",
        "timestamp_col": "timestamp",
        "sampling": "1m",  # Base sampling rate of the raw data
        "features": {
            "file_id": "1OCqEkOWV73Z8e-67fpqVL3r3ugVcfml8",
            "file_name": "bin_futures_full_features",
            "type": "csv",
            "separator": ",",
            "index": "datetime",
            "start": "2024-05-01 00:00:00",
            "end": "2025-05-01 00:00:00",
            "individual_identifier": "close",
            "pair_identifier": "beta",
        },
    },

    "ENV": {
        "include_cash": True,
        # Split the two legs by the pair's beta hedge ratio (dollar beta-neutral)
        # instead of a symmetric 50/50. Set True to enable.
        "beta_adjusted_portfolio": False,
        # Feature-tensor channel holding 'beta'; auto-populated by the notebook
        # from the tensor metadata (FEAT_ORDER). Leave None otherwise.
        "beta_feature_index": None,
        # Optional cap on |beta| used for sizing (guards bad estimates). None = no cap.
        "beta_clip": None,

        # ----- Frequency Configuration -----
        # Base frequency of raw data; experiments resample from this
        "frequency": ["1m", "5m", "30m"],  # Frequencies for multi-frequency experiment

        "action_space_type": "continuous",

        "trading_window_days": "1D",
        "sliding_window_step": "1D",
        "lookback_window": 60,
        # Optional per-frequency lookback override.
        # Falls back to lookback_window when a frequency key is missing.
        "lookback_window_map": {
            "1m": 60,
            "2m": 53,
            "3m": 45,
            "4m": 38,
            "5m": 30,
            "10m": 25,
            "15m": 20,
            "20m": 15,
            "30m": 10,
            "1h": 5,
        },

        # ----- Episode Configuration (NEW) -----
        # Fixed-length episodes ensure uniform data coverage and consistent gradient signal
        "episode_length": None,  # None = auto-calculate from frequency (1 week worth of bars)
        "episode_length_map": {   # Bars per episode by frequency (≈1 week each)
            "1m":  10080,         # 7 * 24 * 60
            "2m":  6360,          # 7 * 24 * 30
            "3m":  4480,          # 7 * 24 * 20
            "4m":  3180,          # 7 * 24 * 15
            "5m":  2016,          # 7 * 24 * 12
            "10m": 1008,          # 7 * 24 * 6
            "15m": 672,           # 7 * 24 * 4
            "20m": 504,           # 7 * 24 * 3
            "30m": 336,           # 7 * 24 * 2
            "1h":  168,           # 7 * 24
            "1d":  7,
        },

        # ----- Transaction Costs -----
        "transaction_costs": {
            "maker_fee_structures": [0.0, 1.7, 5], # based on binance fee tiers (0%: frictionless, 0.017%: >10M volume 14-day, 0.05: base rate)
            "taker_bps": 0,
            "slippage_bps": 0,
            # Vol-dependent slippage parameters (NEW)
            "base_slippage_bps": 0.5,        # Base slippage in bps
            "vol_slippage_multiplier": 2.0,   # How much volatility amplifies slippage
        },

        # ----- Reward Configuration -----
        "reward": {
            # Which reward to optimize during training (single-run default; the
            # grid trains every entry in "reward_functions" below):
            #   "basic"    -> pure net log-return (simplest; rewards PnL directly)
            #   "utility"  -> quadratic utility  x - (lambda/2) x²  (caps position size)
            #   "sharpe"   -> differential Sharpe ratio (risk-adjusted; scale-invariant)
            #   "cagr"     -> differential annualized compound growth (rewards compounding)
            #   "drawdown" -> net return minus a drawdown penalty (Calmar-like blend)
            #   "turnover" -> net return minus turnover + variance penalties (anti-churn)
            #   "sortino"  -> net return with a LOSS-ONLY quadratic penalty: rewards
            #                 gains fully (sizes winners) but penalizes downside,
            #                 scale-sensitive (a real gradient to take positions —
            #                 unlike scale-invariant "sharpe" that leaves SAC flat).
            #   "meanvar"  -> net return minus a quadratic penalty on POSITION size.
            #                 Concave in position => interior, edge-proportional
            #                 sizing (Kelly-style) instead of bang-bang ±1. The
            #                 reward shape that fixes the saturation at its root.
            "type": "sharpe",
            # Reward functions trained by the grid (a grid dimension, like
            # algorithms/frequencies/fees). The full grid is
            # algorithms × frequencies × fees × reward_functions — each entry
            # multiplies the run count, so keep this list short unless you have
            # the compute. Any subset of the seven types above.
            "reward_functions": ["basic", "utility", "sharpe", "drawdown", "sortino", "meanvar"],
            "sharpe_eta": 0.01,               # Adaptation rate for differential Sharpe ratio
            "lambda_basic": 0.01,
            # Risk-aversion of the quadratic utility x - (lambda/2)x². The reward
            # peaks at x = 1/lambda and turns NEGATIVE past x = 2/lambda, where
            # x = return * utility_scale. At lambda=6, utility_scale=100 that peak
            # is ~17 bps/bar and goes negative past ~33 bps — so any sizeable
            # position risks negative reward and the optimum is to stay flat
            # (which is why SAC collapsed to ~0 action). lambda=2 moves the peak to
            # ~50 bps and the zero-crossing to ~100 bps, so directional trades pay.
            "lambda_utility": 2,
            # Utility reward squares the scaled return, so it needs a much smaller
            # scale than reward_scale or it saturates the clip. Tune so a typical
            # per-bar return maps |x| below ~2/lambda_utility.
            "utility_scale": 100.0,
            "reward_clip": 3.0,
            "reward_scale": 10000,            # net_return -> O(1) for basic/cagr/drawdown/turnover
            # ----- "turnover" reward penalties (net return - drag) -----
            #   turnover_penalty_coef: penalty per unit turnover (sum |Δw| over
            #     both legs, range [0, 2]). Discourages churn beyond the fee.
            #   turnover_var_coef: risk penalty on the squared scaled return.
            "turnover_penalty_coef": 0.5,
            "turnover_var_coef": 0.1,
            # ----- "drawdown" reward -----
            # Penalty weight on the current fractional drawdown (in [0,1)). At
            # 10.0 a 5% drawdown costs ~0.5 reward units vs a net-return term ~O(1).
            "dd_penalty_coef": 10.0,
            # ----- "sortino" reward -----
            # reward = s - sortino_down_coef * min(0, s)**2,  s = net_return*sortino_scale.
            # sortino_scale (~1000, NOT reward_scale=1e4) maps a typical per-bar move
            # to |s|~O(1) so the asymmetry stays below ±reward_clip instead of
            # saturating it. sortino_down_coef weights the loss-only quadratic: raise
            # to punish losses harder (more conservative), 0 => same as "basic".
            "sortino_scale": 1000.0,
            "sortino_down_coef": 1.0,
            # ----- "meanvar" reward -----
            # reward = net_return*mv_scale - mv_position_coef * gross**2.
            # mv_scale (~1000, NOT reward_scale=1e4) keeps the PnL term sub-clip so
            # the concave (interior-optimum) tradeoff survives. mv_position_coef is
            # the penalty on squared gross position (|w1|+|w2| in [0,1]): higher =>
            # smaller positions. At these defaults the optimum gross is interior
            # and ~proportional to the expected edge (no ±1 corners).
            "mv_scale": 1000.0,
            "mv_position_coef": 0.5,
        },

        # ----- Turnover control (env-side; does NOT change the action space) -----
        # Reduces cost/turnover drag. The policy still outputs a scalar in [-1, 1]
        # (or a DQN grid index); the env then applies:
        #   dead_zone      : |action| below this -> flat (skip micro-positions that
        #                    only pay fees).
        #   rebalance_band : only rebalance when the target position differs from
        #                    the current one by more than this (sum |Δw|); else
        #                    HOLD (hysteresis -> stops churning adjacent positions).
        # enabled=False reproduces the original every-bar repositioning exactly.
        "turnover_control": {
            "enabled": True,
            "dead_zone": 0.05,
            "rebalance_band": 0.10,
        },

        # ----- Outlier Handling (build-time) -----
        # Disabled: outliers are handled at RUNTIME by the env's per-frequency
        # "return_clip" below (a fixed, interpretable threshold that isolates
        # glitches better than signed-return percentiles), so the cached tensors
        # keep raw returns and the clip is applied per step during training/eval.
        "outlier_handling": {
            "enabled": False,                 # Enable/disable build-time outlier clipping
            "method": "winsorize",            # "winsorize" (percentile clipping) or "zscore" (std clipping)
            "percentile_lower": 1,            # Lower percentile (winsorize method)
            "percentile_upper": 99,           # Upper percentile (winsorize method)
            "zscore_threshold": 3.0,          # Std dev threshold (zscore method)
        },

        # ----- Per-step return clip (runtime, in the env) -----
        # Hard bound on each asset's per-step LOG return before it hits the
        # portfolio, so a data glitch can't spike equity even if the cached
        # tensors still contain outliers. Tight for high-frequency bars where a
        # real move is tiny: 1m typical |r| ~ 1-9 bps (99th pct ~0.016), so 0.02
        # keeps real moves while crushing glitches (the raw 1m tensor reaches
        # |r|~4). Scalar applies to all frequencies; a dict keys by frequency
        # (with "default" for any not listed).
        # Tightened toward each frequency's 99th-pct |log-return| (1m~0.011,
        # 5m~0.024, 30m~0.056) so a clipped bar can't jump equity much past a real
        # move. The old looser bounds let a single clipped 30m glitch still spike
        # equity ~10%; these cap the worst single-bar move near each freq's real
        # 99th pct while still crushing the heavy glitch tail (|r| reaches ~4).
        "return_clip": {"1m": 0.003, "5m": 0.02, "30m": 0.07, "default": 0.05},

        "seed": 42,
    },

    "SPLITS": {
        "data_start": "2024-05-01",
        "data_end": "2025-04-30",

        "train": ["2024-05-01 00:00:00", "2024-12-31 23:59:59"],
        "val":   ["2025-01-01 00:00:00", "2025-02-28 23:59:59"],
        "test":  ["2025-03-01 00:00:00", "2025-04-30 23:59:59"],
    },

    "RL": {
        # ===== Algorithms =====
        "algorithms": ["PPO", "SAC", "DQN", ],  # PPO/SAC use continuous actions; DQN uses discrete
        # Training length is measured in EPOCHS, where 1 epoch = 1 day of bars.
        # Per-frequency timesteps are derived as epochs * bars_per_day(freq)
        # (1m -> 1440, 5m -> 288, 30m -> 48 steps/day), so coarser frequencies get
        # proportionally fewer steps for the same calendar coverage.
        # (An explicit "timesteps" key, if present, overrides this — used by the
        # smoke test for a fixed tiny run regardless of frequency.)
        # SHORT-RUN OVERRIDE: an absolute env-step budget applied to EVERY (algo,
        # freq) run, bypassing the epochs logic below. Set to None (or 0) to
        # restore the full epochs-based budgets. 15000 = quick runs.
        "timesteps": 300000,
        # TRAINING-LENGTH SWEEP: a list makes training length a grid dimension —
        # each value is trained as its own model under .../fee<fee>bps_ts<N>/, so
        # you can find the sweet spot between under- and over-training (short runs
        # size moderately and profit; long runs saturate to bang-bang ±1). None =>
        # no sweep (use the single "timesteps"/epochs budget above).
        # Example: [30000, 75000, 150000].
        "timesteps_grid": [50000, 100000, 200000],
        "epochs": 4000,
        # Per-frequency override of `epochs` (1 epoch = 1 day of bars). Coarse
        # frequencies have far fewer bars/day (1m=1440, 5m=288, 30m=48), so they
        # need many more epochs to accumulate a comparable number of PPO updates.
        # These targets give EACH frequency ~185 PPO iterations (rollout->update
        # cycles) at n_steps=1024, n_envs~6 -- enough to actually converge, vs the
        # old ~4 iterations at 30m (which left it essentially untrained). Any
        # frequency not listed falls back to the flat `epochs` above.
        "epochs_by_freq": {"1m": 800, "5m": 4000, "30m": 24000},
        # Per-ALGORITHM budget (overrides epochs_by_freq when the algo matches).
        # On-policy PPO is sample-inefficient -> large budget (~1.15M steps/run).
        # Off-policy SAC/DQN learn from a replay buffer and are sample-efficient,
        # so they get ~1/8 the steps (~144k). The validation-Sharpe curves showed
        # SAC/DQN PEAK mid-training (~30-70%) then DEGRADE, so a bigger budget
        # produced worse final models — early_stopping (below) + best-checkpoint
        # saving now cut each run at its validation peak, making the shorter
        # budget the right call. Bump only if a run's curve is still climbing at
        # the end (rare here).
        "epochs_by_algo": {
            "PPO": {"1m": 800, "5m": 4000, "30m": 24000},   # ~1.15M steps/run
            "SAC": {"1m": 100, "5m": 500,  "30m": 3000},    # ~144k steps/run
            "DQN": {"1m": 100, "5m": 500,  "30m": 3000},    # ~144k steps/run
        },
        "policy": "MlpPolicy",  # Will be overridden to use CNN extractor
        "n_envs": "auto",       # PPO parallel env workers; "auto" = min(cpu-2, 6) bounded by free RAM (1 for SAC/DQN)
        # ----- Grid concurrency (number of (algo,freq,fee,reward) runs in parallel) -----
        # Mirrors EVAL.eval_max_parallel. "auto" = ~half the cores, bounded by free
        # RAM; an int pins it (e.g. 4 on a busy 16 GB box). The notebook grid cell
        # reads this instead of a hardcoded value.
        "max_parallel": 6,   # lowered from 8: 8 OOM-crashed the kernel on this 16GB box
        # RAM-protection guard. When True, grid concurrency is held STRICTLY to
        # half the cores — bypassing both "max_parallel" above and the free-RAM
        # reduction (which can otherwise collapse "auto" to 1 under memory
        # pressure). Deterministic, conservative scheduling. False -> use
        # "max_parallel" with RAM bounding.
        "ram_protection_guard": False,
        "gamma": 0.995,
        "learning_rate": 3e-4,
        # Per-algorithm starting LR override (each decays to 1e-5 over the run).
        # Off-policy SAC/DQN diverge more easily at PPO's 3e-4 — a large step on a
        # bootstrapped Q-target is a common cause of the value-function blow-ups
        # seen in their Sharpe curves — so they train at a lower rate. PPO keeps
        # the shared 3e-4. Remove an algo's entry to fall back to "learning_rate".
        "learning_rate_by_algo": {"PPO": 3e-4, "SAC": 1e-4, "DQN": 1e-4},
        "batch_size": 128,

        # ===== PPO =====
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "clip_range_vf": 0.2,        # clip value function too
        "n_steps": 1024,             # Smaller rollout -> ~2x more policy updates per timestep budget (was 2048)
        # Reduced 15 -> 10: 15 passes over each rollout overfit the policy to that
        # batch and helped drive the bang-bang saturation seen on the test set
        # (PPO sat at |action|~1, %flat=0, MaxDD down to -95%). 10 is the SB3
        # default and trains more stably.
        "n_epochs": 10,
        # Entropy START, annealed -> ent_coef_final by EntropyAnnealCallback.
        # SLASHED from 0.05/0.005: a high entropy bonus inflated the Gaussian
        # policy's std so sampled actions slammed into the ±1 clip and churned
        # (high ActStd + turnover -> drawdowns). The PPO runs that ended with LOW
        # action variance were the only profitable ones (1m/5bps: ActStd 0.14 ->
        # Sharpe +0.80), so we want a much smaller exploration bonus here.
        "ent_coef": 0.01,            # Entropy coef START
        # RAISED 0.001 -> 0.005: annealing entropy nearly to zero let the policy
        # fully sharpen onto the ±1 corners late in training (short 15k-step runs,
        # with entropy still high, sized moderately and were MORE profitable). A
        # higher floor keeps the policy stochastic so it never collapses to pure
        # bang-bang. (Set == ent_coef to disable annealing entirely.)
        "ent_coef_final": 0.005,     # Entropy coef END
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "use_sde": False,           # gSDE can destabilize training; off by default (single source of truth)
        "sde_sample_freq": -1,

        # ===== Off-Policy (SAC / DQN) =====
        "buffer_size": 200000,           # Auto-capped at "timesteps" in create_model (a larger buffer can't fill)
        "learning_starts": 1000,         # Shorter warmup (was 5000; too long causes stale buffer)
        "tau": 0.005,
        "train_freq": 8,                 # Gradient update every 8 env steps (was 4). On CPU the per-step
                                         # backprop (twin critics + actor) dominates wall-clock, so halving
                                         # update frequency roughly halves SAC/DQN runtime.
        "gradient_steps": 2,             # RAISED 1 -> 2. With train_freq=8 this is 0.25 updates/env-step
                                         # (was 0.125). At 0.125 the off-policy critics/actor were badly
                                         # undertrained on the ~144k-step budget (~18k gradient updates),
                                         # consistent with what the curves showed: SAC's Q never learned a
                                         # tradeable signal (policy collapsed to flat, FV~1.000) and DQN's
                                         # Q was unstable (rewards -2 to -9, FV<1). 0.25 doubles learning
                                         # per env-step at ~2x the SAC/DQN backprop wall-clock; revert to 1
                                         # if runtime is the binding constraint. Still 1/2 of SB3's typical
                                         # 0.5, so headroom remains if Q-learning is still undertrained.
        "ent_coef_SAC": "auto",
        # SAC target policy entropy. SB3 "auto" = -action_dim (= -1 for the 1-D
        # action), which permits a near-deterministic policy — and with the
        # risk-penalizing utility reward that optimum is "always ~0 / stay flat".
        # The test set confirmed the collapse: SAC sat at |action|~0.01-0.15,
        # %flat up to 1.0, so its only "wins" were inactivity avoiding losses.
        # Raised 0.5 -> 1.0. The previous 0.5 did NOT break the collapse — every
        # SAC cell still ended at FinalValue ~1.000 (policy parked flat, taking
        # negligible positions), so its noisy Sharpe was just noise around a ~0
        # PnL curve. There is no "small positive flat Sharpe" left to protect
        # (flat earns ~0 here, not a win), so push the target entropy higher to
        # force a genuinely wider action distribution and surface whether SAC has
        # any edge at all. Paired with the higher gradient_steps so the critic can
        # actually learn the value of those positions. Back off only if forced
        # trading produces large negative FV (real bleed) rather than ~flat.
        # Raised 1.0 -> 2.0: at 1.0 SAC still collapsed to ~flat for EVERY reward
        # (FinalValue ~1.0, %flat ~0.88, |action| ~0.02). A higher target entropy
        # forces the auto-tuned ent_coef to keep a genuinely wider action
        # distribution, so SAC actually takes positions instead of parking in cash.
        "target_entropy_SAC": 2.0,
        # DQN exploration schedule. Widened because DQN converged to a losing
        # greedy policy on every cell (Sharpe -3.8 to -18.6, MaxDD to -97%):
        # explore over a larger fraction of training (0.1 -> 0.25) and keep more
        # residual exploration (final eps 0.05 -> 0.10) so it doesn't lock onto a
        # bad Q-estimate early. Paired with the lower DQN learning rate above.
        "exploration_fraction": 0.25,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.10,
        # DQN target-network sync. Primary knob is a FRACTION of total timesteps,
        # so it scales with the (epochs-based, per-frequency) budget instead of a
        # fixed step count. Set "target_update_interval" to an int to override.
        "target_update_fraction": 0.02,
        "target_update_interval": None,

        # ===== DQN Specific =====
        # Discrete action grid is generated from this step over the SAME [-1, 1]
        # interval the continuous algorithms use. COARSENED 0.1 -> 0.2: step=0.1
        # gave 21 actions and DQN churned among adjacent micro-positions, bleeding
        # to fees (worst at fee5bps: FV 0.968). step=0.2 -> 11 actions
        # (-1.0, -0.8, ..., 1.0): fewer, more decisive position levels mean less
        # fee-churn and a smaller Q output head, which is easier and more stable to
        # learn on the short off-policy budget. To pin an explicit grid instead,
        # add a "discrete_actions" list here (it overrides the step).
        "discrete_action_step": 0.2,

        # ===== Feature Extractor =====
        "feature_extractor": "cnn",   # "cnn" or "mlp"
        "cnn_features_dim": 128,      # Output dim of CNN feature extractor
        "net_arch_pi": [64, 64],      # Policy network hidden layers
        "net_arch_vf": [64, 64],      # Value function hidden layers

        # ===== VecNormalize =====
        "normalize_obs": True,
        "normalize_reward": True,
        "clip_obs": 10.0,
    },

    "EVAL": {
        "plots": True,
        # Equity-panel y-axis in plot_comparison. Default (False) is a linear axis
        # shown as indexed performance (% of starting capital, 1.0 = 100%) with the
        # view floored at 0 so curves diving negative are cut off. Set True for a
        # log axis instead.
        "equity_plot_log_scale": False,
        "reports_dir": "./reports",
        # Algorithms to evaluate. None => auto-discover every algorithm that has
        # models on disk (models/algo_<A>/), so the eval cell runs whatever has
        # been trained — this session or a previous run. Set an explicit list
        # (e.g. ["SAC", "DQN"]) to restrict.
        "eval_algorithms": None,
        # ----- Per-run plot tree (eval) -----
        # Evaluation saves a hierarchy of comparison plots under
        #   reports_dir/<YYMMDD_HHMM>_plots/<beta>/<reward>/<algo>/<freq>/
        # with an aggregate plot at EVERY level (each node compares all models in
        # its subtree). Only nodes that have >=1 evaluated model are created.
        #
        # Each model records its reward type + beta flag in a model_card.json at
        # train time; models without one fall back to the current ENV settings.
        # beta_variant_names maps the beta_adjusted_portfolio bool to the level-1
        # folder name. eval_reward_types / eval_beta_variants optionally restrict
        # which reward types / beta variants are plotted (None => all present).
        "beta_variant_names": {True: "beta", False: "standard"},
        "eval_reward_types": None,    # e.g. ["utility", "sharpe"]; None => all present
        "eval_beta_variants": None,   # e.g. ["standard"]; None => all present
        # ----- Eval segment subsampling (speed) -----
        # Backtesting replays each model bar-by-bar (sequential: every obs carries
        # the prior step's position, so it can't be batched). The 1m test set is
        # millions of bars, so a full eval takes hours. Cap the number of
        # (pair, interval) segments evaluated PER FREQUENCY to get fast,
        # representative metrics: selected segments are spread evenly across the
        # ordered list so coverage spans pairs and dates. The same subset is used
        # for models and baselines, so curves stay comparable. None / 0 => use all
        # segments (full, faithful). Per-frequency dict with "default" fallback,
        # or a scalar for every frequency.
        # Uniform across frequencies so every timeframe evaluates the SAME number
        # of (pair, day) episodes -> their calendar-day spans line up (see
        # plot_x_axis="calendar"). Raise for more exact metrics (slower), lower
        # for speed; keep it the same for all frequencies for aligned plots.
        # 1m is ~30x heavier PER BAR than 30m (1440 vs 48 bars/segment) and the
        # backtest is sequential (each step needs the prior position), so 300 1m
        # segments = ~432k predict() calls/model -> hours + swap thrash ("stuck").
        # 30 spread-out 1m segments give representative metrics at ~10x less work.
        "eval_max_segments": {"1m": 30, "5m": 150, "30m": 300, "default": 150},
        # Parallelize the per-model backtests across processes (mirrors training):
        # test tensors are shared once via memmap, each worker backtests one model.
        # Set False for the sequential path (per-model TESTING blocks + progress).
        "parallel_eval": True,
        "eval_max_parallel": "auto",   # concurrent backtests; "auto" = ~half cores, RAM-bounded
        # ----- Plot selection (which slice of the trained grid to visualize) -----
        # Analogous to eval_algorithms. None => use everything available.
        # Comparison-plot x-axis. "fraction" normalizes every curve to 0–100% of
        # its length so different frequencies align (their stitched equity curves
        # span different numbers of (pair, day) episodes, so raw "trading days"
        # diverge — e.g. 1m far longer than 30m). "days" keeps cumulative trading
        # days (only comparable within one frequency).
        # "calendar" = trading days where each (pair, day) episode counts as one
        # day regardless of bar size, so 1m/5m/30m curves align on the same axis
        # (the model holds one bar = the frequency's wall-clock between trades, so
        # the calendar time traded is identical across frequencies). "days" =
        # cumulative bars/bars-per-day (diverges across frequencies). "fraction" =
        # 0-100% of each curve's length.
        "plot_x_axis": "calendar",   # "calendar" | "days" | "fraction"
        "plot_frequencies": ["1m", "5m", "30m"],   # e.g. ["1m", "30m"]; None => all ENV["frequency"]
        "plot_fees": None,          # e.g. [0.0, 5]; None => all maker_fee_structures
        "plot_algorithms": None,    # e.g. ["PPO"]; None => eval_algorithms
        # Overlay the Cash / Equal-Weight B&H / Value-Weighted baselines (dashed)
        # on the per-frequency comparison plots. Set False to hide all baselines.
        "include_baselines": False,
        # Drop blown-up models from the comparison plots: any model whose test
        # MaxDrawdown is at or below this fraction (-0.95 = lost 95%+) is
        # excluded so its crash-to-zero curve doesn't dominate the axis.
        # None disables the filter. Applies to models only, not baselines.
        "exclude_maxdd_below": -0.95,
        # Validation cadence: evaluate ~n_evals times per run. The step interval
        # is derived as timesteps // n_evals, so it scales with the epochs-based
        # (per-frequency) budget instead of being a fixed step count. Set
        # "frequency" to an int to force a fixed interval instead.
        "n_evals": 8,
        "frequency": None,
        # Metric used to (a) pick the best checkpoint and (b) drive early stopping:
        #   "logreturn" -> mean per-episode total log-return ln(final/initial).
        #                  STABLE and monotonic with compounding. (Default.)
        #   "median_fv" -> median per-episode FinalValue (robust to one lucky spike).
        #   "sharpe"    -> mean per-episode annualized Sharpe.
        # NOTE: raw annualized "cagr" is NOT used for selection — on ~1-week
        # validation episodes it explodes over ~20 orders of magnitude, so its
        # argmax just grabs the luckiest episode and rewards high-variance bang-bang
        # policies. ("cagr" here is accepted but aliased to "logreturn".) CAGR and
        # Sharpe are still computed and logged for reference.
        "val_selection_metric": "logreturn",
        # Episodes averaged per validation eval. RAISED 3 -> 6: each eval samples
        # this many random (pair, day) val episodes, and at 3 the validation-Sharpe
        # curve was dominated by sampling noise (swings of +17 -> -150 between
        # adjacent evals on near-flat equity). Best-checkpoint saving AND early
        # stopping both key off this number, so a noisy estimate was selecting
        # lucky-spike checkpoints rather than genuinely better policies. 6 roughly
        # halves the estimator's variance for a proportional bump in eval time
        # (eval is far cheaper than the training it guides, so this is worth it).
        "n_eval_episodes": 5,
        "save_freq": 144000,
        # ----- Early stopping (overfitting guard) -----
        # Stop training when validation Sharpe fails to beat its running best by
        # more than min_delta for `patience` consecutive evaluations. The best
        # checkpoint (highest validation Sharpe) is always saved, so stopping
        # only avoids burning compute on the post-peak decline — it can't lose a
        # better model. ENABLED: the SAC/DQN curves peak mid-run then degrade, so
        # this both saves time and stops shipping degraded final weights.
        "early_stopping": True,
        # Patience = consecutive non-improving validation evals before stopping.
        # There are ~n_evals (=20) evals per run for EVERY frequency (eval_every =
        # timesteps // n_evals), so patience is a count of evals = a fraction of
        # the run: patience 8 ≈ stop ~40% of training after the global peak.
        # Kept deliberately CONSERVATIVE so a noisy plateau or a late second peak
        # (some runs peaked ~70-100%) isn't cut off prematurely. Per-frequency
        # dict; "default" covers any frequency not listed. Raise to be even more
        # patient; lower to reclaim more compute.
        "early_stopping_patience": {"1m": 10, "5m": 8, "30m": 6, "default": 8},
        # Compared against the running BEST (not the previous eval), so the
        # no-improve counter only climbs once past the global peak. 0.0 = any new
        # global max resets it (most lenient / least likely to stop early).
        "early_stopping_min_delta": 0.0,
        # Stop a run early when its policy collapses to a degenerate action
        # (action std < action_std_threshold, or |mean action| >
        # action_extreme_threshold — i.e. saturated to ±1 / stuck flat). False =
        # let every model train its full step budget regardless of collapse and
        # judge it on final metrics (collapse is still LOGGED as a warning, just
        # not acted on). True = halt the run as soon as collapse is detected.
        "stop_on_collapse": False,
        "action_std_threshold": 0.01,
        "action_extreme_threshold": 1,
    },

    "IO": {
        "models_dir": "./models",
        "tb_logdir": "./tb_logs",
    },
}


# ============================================================================
# Annualization factors for different timeframes
# ============================================================================
ANNUALIZATION = {
    "1m":  365 * 24 * 60,
    "2m":  365 * 24 * 30,
    "3m":  365 * 24 * 20,
    "4m":  365 * 24 * 15,
    "5m":  365 * 24 * 12,
    "10m": 365 * 24 * 6,
    "15m": 365 * 24 * 4,
    "20m": 365 * 24 * 3,
    "30m": 365 * 24 * 2,
    "1h":  365 * 24,
    "1d":  365,
}