CONFIG = {
    "DATA": {
        "forward_fill": True,
        "drop_na_after_ffill": True,
        # Restrict episodes to genuinely-active (pair, day) selections, read from
        # the raw (non-forward-filled) beta. The dataset is a rolling top-K
        # cointegration screen, so most pairs are inactive on a given day; the
        # forward-filled panel would mark every pair active throughout. Changing
        # this invalidates the tensor cache (config hash).
        "active_selection_only": True,
        # Minimum fraction of a window the raw beta must be present for the pair to
        # count as active (selection is day-aligned, so coverage is 0 or ~1).
        "active_min_coverage": 0.99,
        # Outlier blocking: drop any (pair, interval) segment containing a glitch-
        # scale bar (|log-return| on either leg > outlier_threshold) from both
        # training and evaluation. Threshold is on the raw per-bar log return.
        "exclude_outliers": True,
        "outlier_threshold": 0.15,
        "cache_data": True,
        "cache_dir": "./data_cache",
        "timestamp_format": "%Y-%m-%d %H:%M:%S",
        "asset_price_format": "{ASSET}_{FEATURE}",
        "pair_feature_format": "{ASSET1}_{ASSET2}_{FEATURE}",
        "timestamp_col": "timestamp",
        "sampling": "1m",  # base sampling rate of the raw data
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
        # rather than a symmetric 50/50.
        "beta_adjusted_portfolio": False,
        # Feature-tensor channel holding beta; auto-populated from tensor metadata.
        "beta_feature_index": None,
        "beta_clip": None,  # optional cap on |beta| used for sizing (None = no cap)

        # Trading frequencies; coarser frequencies are resampled from the 1m base.
        "frequency": ["1m"],

        "action_space_type": "continuous",

        "trading_window_days": "1D",
        "sliding_window_step": "1D",
        "lookback_window": 60,
        # Per-frequency lookback override; falls back to lookback_window otherwise.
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

        # Fixed-length episodes give uniform data coverage and a consistent
        # gradient signal. None auto-selects from frequency (about one week of bars).
        "episode_length": None,
        "episode_length_map": {   # bars per episode by frequency (~1 week each)
            "1m":  10080,
            "2m":  6360,
            "3m":  4480,
            "4m":  3180,
            "5m":  2016,
            "10m": 1008,
            "15m": 672,
            "20m": 504,
            "30m": 336,
            "1h":  168,
            "1d":  7,
        },

        "transaction_costs": {
            # Fee tiers (bps) applied as the per-trade cost; a grid dimension.
            "maker_fee_structures": [0.0, 1.7, 5],
            "taker_bps": 0,
            "slippage_bps": 0,
            "base_slippage_bps": 0.5,        # base slippage (bps)
            "vol_slippage_multiplier": 2.0,  # volatility amplification of slippage
        },

        "reward": {
            # Active reward for a single run; the grid trains every entry in
            # "reward_functions". Available rewards (all evaluated net of cost):
            #   basic    - net log-return (rewards PnL directly)
            #   utility  - quadratic utility x - (lambda/2) x^2 (caps position size)
            #   sharpe   - differential Sharpe ratio (risk-adjusted, scale-invariant)
            #   cagr     - differential annualised compound growth
            #   drawdown - net return minus a drawdown penalty (Calmar-like)
            #   turnover - net return minus turnover and variance penalties
            #   sortino  - net return with a loss-only quadratic penalty
            #   meanvar  - net return minus a quadratic penalty on position size,
            #              giving interior (edge-proportional) sizing
            "type": "sharpe",
            # Reward functions trained by the grid (one model per entry).
            "reward_functions": ["basic", "utility", "sharpe", "drawdown", "sortino", "meanvar"],
            "sharpe_eta": 0.01,    # adaptation rate of the differential Sharpe ratio
            "lambda_basic": 0.01,
            # Risk aversion of the quadratic utility (x = return * utility_scale):
            # the reward peaks at x = 1/lambda and turns negative past x = 2/lambda.
            "lambda_utility": 2,
            # Return scaling for the utility reward (kept small so the squared term
            # does not saturate the reward clip).
            "utility_scale": 100.0,
            "reward_clip": 3.0,
            "reward_scale": 10000,  # scales net_return to O(1) for the PnL-based rewards
            # "turnover" reward: penalty per unit turnover (sum |dw|, range [0, 2])
            # plus a variance penalty on the squared scaled return.
            "turnover_penalty_coef": 0.5,
            "turnover_var_coef": 0.1,
            # "drawdown" reward: penalty weight on the current fractional drawdown.
            "dd_penalty_coef": 10.0,
            # "sortino" reward: reward = s - sortino_down_coef * min(0, s)^2 with
            # s = net_return * sortino_scale (own scale so the asymmetry stays below
            # the clip). Higher down_coef penalises losses more.
            "sortino_scale": 1000.0,
            "sortino_down_coef": 1.0,
            # "meanvar" reward: reward = net_return * mv_scale - mv_position_coef *
            # gross^2 (gross = |w1| + |w2| in [0, 1]). The position penalty makes the
            # optimum interior; higher mv_position_coef gives smaller positions.
            "mv_scale": 1000.0,
            "mv_position_coef": 0.5,
        },

        # Turnover control (applied to the resolved position, not the action space).
        # dead_zone: treat |action| below this as flat. rebalance_band: hold the
        # current position unless the target differs by more than this (hysteresis).
        # enabled=False reproduces every-bar repositioning.
        "turnover_control": {
            "enabled": True,
            "dead_zone": 0.05,
            "rebalance_band": 0.10,
        },

        # Build-time outlier clipping. Disabled: outliers are handled at runtime by
        # the per-frequency "return_clip" below, so the cached tensors keep raw
        # returns and the clip is applied per step.
        "outlier_handling": {
            "enabled": False,
            "method": "winsorize",            # "winsorize" (percentile) or "zscore" (std)
            "percentile_lower": 1,
            "percentile_upper": 99,
            "zscore_threshold": 3.0,
        },

        # Per-step hard bound on each leg's log return before it reaches the
        # portfolio, so a data glitch cannot spike equity. Set near each frequency's
        # 99th-percentile |log-return|. Scalar applies to all frequencies; a dict
        # keys by frequency with a "default" fallback.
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
        # PPO and SAC use the continuous action; DQN uses a discrete action grid.
        "algorithms": ["PPO", "SAC", "DQN", ],
        # Absolute env-step budget applied to every run, overriding the epochs
        # logic below. None (or 0) restores the epochs-based budgets.
        "timesteps": 300000,
        # Training-length sweep: a list makes the budget a grid dimension (each
        # value trained as its own model under .../fee<fee>bps_ts<N>/). None = off.
        "timesteps_grid": [50000, 100000, 200000],
        # Base budget when "timesteps" is unset: 1 epoch = 1 day of bars, so the
        # per-frequency step count is epochs * bars_per_day(freq).
        "epochs": 4000,
        # Per-frequency epoch override. Coarse frequencies have far fewer bars/day
        # (1m=1440, 5m=288, 30m=48) and so need more epochs for a comparable number
        # of policy updates.
        "epochs_by_freq": {"1m": 800, "5m": 4000, "30m": 24000},
        # Per-algorithm budget (overrides epochs_by_freq). On-policy PPO is sample-
        # inefficient and gets a large budget (~1.15M steps/run); off-policy SAC/DQN
        # learn from a replay buffer and get ~1/8 the steps.
        "epochs_by_algo": {
            "PPO": {"1m": 800, "5m": 4000, "30m": 24000},   # ~1.15M steps/run
            "SAC": {"1m": 100, "5m": 500,  "30m": 3000},    # ~144k steps/run
            "DQN": {"1m": 100, "5m": 500,  "30m": 3000},    # ~144k steps/run
        },
        "policy": "MlpPolicy",  # overridden to use the CNN feature extractor
        "n_envs": "auto",       # PPO env workers ("auto" = min(cpu-2, 6); 1 for SAC/DQN)
        # Grid concurrency (parallel training runs). An int pins it; "auto" uses
        # ~half the cores, bounded by free RAM.
        "max_parallel": 6,
        # When True, pin concurrency strictly to half the cores (bypasses
        # max_parallel and the free-RAM reduction).
        "ram_protection_guard": False,
        "gamma": 0.995,
        "learning_rate": 3e-4,
        # Per-algorithm starting learning rate (each decays to 1e-5 over the run);
        # off-policy SAC/DQN use a lower rate for Q-target stability.
        "learning_rate_by_algo": {"PPO": 3e-4, "SAC": 1e-4, "DQN": 1e-4},
        "batch_size": 128,

        # ===== PPO =====
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "clip_range_vf": 0.2,        # also clip the value function
        "n_steps": 1024,             # rollout length
        "n_epochs": 10,              # optimisation passes per rollout
        "ent_coef": 0.01,            # entropy coefficient (start of the anneal)
        # Annealed entropy floor: kept non-zero so the policy stays stochastic and
        # does not sharpen onto the +/-1 action bounds late in training. Set equal
        # to ent_coef to disable annealing.
        "ent_coef_final": 0.005,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "use_sde": False,            # gSDE can destabilise training; off by default
        "sde_sample_freq": -1,

        # ===== Off-policy (SAC / DQN) =====
        "buffer_size": 200000,       # replay buffer; capped at "timesteps" in create_model
        "learning_starts": 1000,     # warm-up steps before the first gradient update
        "tau": 0.005,
        "train_freq": 8,             # gradient update every 8 env steps
        "gradient_steps": 2,         # updates per training step (0.25 updates/env-step)
        "ent_coef_SAC": "auto",
        # SAC target policy entropy. Raised above the SB3 default so the auto-tuned
        # entropy coefficient keeps a wider action distribution; with the lower
        # default the SAC policy collapses to a near-flat (cash) position.
        "target_entropy_SAC": 2.0,
        # DQN exploration schedule: explore over a larger fraction of training and
        # retain residual exploration to avoid locking onto a poor early Q-estimate.
        "exploration_fraction": 0.25,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.10,
        # DQN target-network sync as a fraction of total timesteps (scales with the
        # budget). Set "target_update_interval" to an int to override.
        "target_update_fraction": 0.02,
        "target_update_interval": None,

        # ===== DQN =====
        # Spacing of the discrete action grid over [-1, 1] (0.2 -> 11 levels). A
        # coarser grid reduces fee-churn and the size of the Q output head. An
        # explicit "discrete_actions" list, if added, overrides this.
        "discrete_action_step": 0.2,

        # ===== Feature extractor =====
        "feature_extractor": "cnn",   # "cnn" or "mlp"
        "cnn_features_dim": 128,       # output dim of the CNN feature extractor
        "net_arch_pi": [64, 64],      # policy network hidden layers
        "net_arch_vf": [64, 64],      # value network hidden layers

        # ===== VecNormalize =====
        "normalize_obs": True,
        "normalize_reward": True,
        "clip_obs": 10.0,
    },

    "EVAL": {
        "plots": True,
        # Equity-panel y-axis: False = linear indexed performance (start = 100%);
        # True = log scale.
        "equity_plot_log_scale": False,
        "reports_dir": "./reports",
        # Algorithms to evaluate. None auto-discovers every trained model on disk
        # (by reading each model_card); set a list to restrict.
        "eval_algorithms": None,
        # Per-run plot tree: an aggregate comparison plot is saved at every node of
        #   reports_dir/<YYMMDD_HHMM>_plots/<ts>/<beta>/<reward>/<algo>/<freq>/
        # Each model records its reward and beta variant in a model_card at train
        # time. beta_variant_names maps the beta_adjusted_portfolio flag to a folder
        # name; eval_reward_types / eval_beta_variants optionally restrict the plot.
        "beta_variant_names": {True: "beta", False: "standard"},
        "eval_reward_types": None,    # None => all present
        "eval_beta_variants": None,   # None => all present
        # Maximum number of (pair, interval) segments back-tested per frequency.
        # The test period contains roughly 294 (pair, day) segments, so a cap of 300
        # evaluates the full test set at every frequency. The backtest is sequential
        # (each step needs the prior position), so the 1m evaluation is by far the
        # heaviest in wall-clock; lower this only to trade fidelity for speed.
        # None or 0 also uses all segments.
        "eval_max_segments": {"1m": 300, "5m": 300, "30m": 300, "default": 300},
        # Run the per-model backtests across processes (shared test tensors via
        # memmap); False uses the sequential path.
        "parallel_eval": True,
        "eval_max_parallel": "auto",   # concurrent backtests ("auto" = ~half cores)
        # Shared comparison-plot x-axis. "calendar" counts each (pair, day) episode
        # as one day so frequencies align; "days" is cumulative bars/bars-per-day
        # (comparable within one frequency only); "fraction" normalises each curve
        # to 0-100% of its length.
        "plot_x_axis": "calendar",
        "plot_frequencies": ["1m", "5m", "30m"],   # None => all ENV["frequency"]
        "plot_fees": None,          # None => all fee tiers
        "plot_algorithms": None,    # None => eval_algorithms
        # Overlay the cash / buy-and-hold / beta-hedge baselines on the per-frequency
        # comparison plots.
        "include_baselines": False,
        # Drop blown-up models (test MaxDrawdown <= this) from the comparison plots
        # so their crash-to-zero curves do not dominate the axis. None disables.
        "exclude_maxdd_below": -0.95,
        # Number of validations per run (interval = timesteps // n_evals).
        "n_evals": 8,
        "frequency": None,          # int overrides the derived validation interval
        # Metric for checkpoint selection and early stopping:
        #   logreturn - mean per-episode log-return ln(final/initial); stable.
        #   median_fv - median per-episode final value (robust to a lucky spike).
        #   sharpe    - mean per-episode annualised Sharpe.
        # Annualised CAGR is not used for selection (it explodes on short episodes);
        # "cagr" is accepted but aliased to "logreturn". All metrics are still logged.
        "val_selection_metric": "logreturn",
        # Episodes averaged per validation eval (reduces sampling noise in the
        # estimate that drives checkpoint selection and early stopping).
        "n_eval_episodes": 5,
        "save_freq": 144000,
        # Early stopping: stop when the validation metric fails to beat its running
        # best by more than min_delta for `patience` consecutive evals. The best
        # checkpoint is always saved, so stopping only avoids post-peak compute.
        "early_stopping": True,
        # Consecutive non-improving evals before stopping, per frequency (kept
        # conservative so a noisy plateau or a late second peak is not cut off).
        "early_stopping_patience": {"1m": 10, "5m": 8, "30m": 6, "default": 8},
        # Compared against the running best; 0.0 = any new global maximum resets it.
        "early_stopping_min_delta": 0.0,
        # Stop a run when the policy collapses to a degenerate action (std below
        # action_std_threshold or |mean action| above action_extreme_threshold).
        # False logs the collapse but trains the full budget.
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
# Annualisation factors (periods per year) for each timeframe.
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
