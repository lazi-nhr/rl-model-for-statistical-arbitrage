CONFIG = {
    "DATA": {
        "forward_fill": True,
        "drop_na_after_ffill": True,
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
            # Which reward to optimize during training:
            #   "sharpe"  -> differential Sharpe ratio (risk-adjusted, path-aware)
            #   "utility" -> quadratic utility  x - (lambda/2) x²  (penalizes large/vol returns)
            #   "basic"   -> scaled return minus a volatility penalty
            "type": "utility",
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
            "reward_scale": 10000,            # Scale factor for "basic" reward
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
        "return_clip": {"1m": 0.005, "5m": 0.03, "30m": 0.10, "default": 0.05},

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
        "algorithms": ["SAC"],  # PPO/SAC use continuous actions; DQN uses discrete
        # Training length is measured in EPOCHS, where 1 epoch = 1 day of bars.
        # Per-frequency timesteps are derived as epochs * bars_per_day(freq)
        # (1m -> 1440, 5m -> 288, 30m -> 48 steps/day), so coarser frequencies get
        # proportionally fewer steps for the same calendar coverage.
        # (An explicit "timesteps" key, if present, overrides this — used by the
        # smoke test for a fixed tiny run regardless of frequency.)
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
        # On-policy PPO is sample-inefficient -> large budget (~1.15M steps/run,
        # ~188 update iterations). Off-policy SAC/DQN learn from a replay buffer
        # (a gradient update every `train_freq` steps) AND collect single-env with
        # a heavy twin-critic backprop, so the PPO budget is both wasteful and
        # brutally slow for them. Give SAC/DQN ~1/8 the steps (~144k/run, ~18k
        # gradient updates at train_freq=8) — plenty for off-policy convergence
        # and far faster. Bump these if SAC/DQN look undertrained; trim for speed.
        "epochs_by_algo": {
            "PPO": {"1m": 800, "5m": 4000, "30m": 24000},   # ~1.15M steps/run
            "SAC": {"1m": 100, "5m": 500,  "30m": 3000},    # ~144k steps/run
            "DQN": {"1m": 100, "5m": 500,  "30m": 3000},    # ~144k steps/run
        },
        "policy": "MlpPolicy",  # Will be overridden to use CNN extractor
        "n_envs": "auto",       # PPO parallel env workers; "auto" = min(cpu-2, 6) bounded by free RAM (1 for SAC/DQN)
        "gamma": 0.995,
        "learning_rate": 3e-4,
        "batch_size": 128,

        # ===== PPO =====
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "clip_range_vf": 0.2,        # clip value function too
        "n_steps": 1024,             # Smaller rollout -> ~2x more policy updates per timestep budget (was 2048)
        "n_epochs": 15,              # More gradient passes per rollout (was 10) -- more learning per step collected
        "ent_coef": 0.05,            # Entropy coef START; annealed by EntropyAnnealCallback (PPO)
        "ent_coef_final": 0.005,     # Entropy coef END (set == ent_coef to disable annealing)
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
        "gradient_steps": 1,             # One gradient step per update (was 2). Combined with train_freq=8
                                         # this is 0.125 updates/env-step (was 0.5) -> ~4x fewer backprops.
        "ent_coef_SAC": "auto",
        # SAC target policy entropy. SB3 "auto" = -action_dim (= -1 for the 1-D
        # action), which permits a near-deterministic policy — and with the
        # risk-penalizing utility reward that optimum is "always ~0 / stay flat".
        # Raising it (e.g. 0.0) forces a wider action distribution so SAC actually
        # takes positions. Pair with a lower `lambda_utility` so directional
        # trades aren't reward-penalized into the do-nothing corner.
        "target_entropy_SAC": 0.0,
        "exploration_fraction": 0.1,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.05,
        # DQN target-network sync. Primary knob is a FRACTION of total timesteps,
        # so it scales with the (epochs-based, per-frequency) budget instead of a
        # fixed step count. Set "target_update_interval" to an int to override.
        "target_update_fraction": 0.02,
        "target_update_interval": None,

        # ===== DQN Specific =====
        # Discrete action grid is generated from this step over the SAME [-1, 1]
        # interval the continuous algorithms use: step=0.1 -> 21 actions
        # (-1.0, -0.9, ..., 1.0). To pin an explicit grid instead, add a
        # "discrete_actions" list here (it overrides the step).
        "discrete_action_step": 0.1,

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
        "eval_max_segments": {"1m": 300, "5m": 300, "30m": 300, "default": 300},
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
        "n_evals": 20,
        "frequency": None,
        "n_eval_episodes": 3,
        "save_freq": 144000,
        # ----- Early stopping (overfitting guard) -----
        # Stop training when validation Sharpe fails to improve by more than
        # min_delta for `patience` consecutive evaluations. The best checkpoint
        # (highest validation Sharpe) is already saved, so training halts before
        # drifting further into overfitting.
        "early_stopping": False,
        # Patience = consecutive non-improving validation evals before stopping.
        # May be an int (same for every frequency) or a per-frequency dict, where
        # "default" covers any frequency not listed. High-frequency runs (1m) get
        # many more eval points and benefit from a longer plateau before we call
        # it — e.g. tolerate 20 flat evals at 1m vs 5 at 30m.
        "early_stopping_patience": {"1m": 20, "5m": 10, "30m": 5, "default": 5},
        "early_stopping_min_delta": 0.0,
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