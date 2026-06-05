"""
StatArbEnv — Improved RL environment for statistical arbitrage.

Key improvements over the original PortfolioWeightsEnvUtility:
1. Differential Sharpe Ratio reward (Moody & Saffell 1998)
2. Fixed-length episodes with uniform random start sampling
3. Pair identity in observations (one-hot encoded)
4. Vol-dependent slippage
5. Observation structured as (n_features, lookback) — not flattened
   (flattening is deferred to the feature extractor for CNN compatibility)
6. Reward scaling so value function can learn effectively
"""

from __future__ import annotations

import math
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class StatArbEnv(gym.Env):
    """
    Statistical Arbitrage environment with continuous or discrete action space.

    Observation layout (flat vector):
        [ market_features(n_features * lookback) | position(3) | pair_id(n_pairs) ]

    Action (continuous, algorithm="PPO"|"SAC"):
        Scalar in [-1, 1].
        -1 → max short asset1 / long asset2
         0 → 100 % cash
        +1 → max long asset1 / short asset2
        With ``beta_adjusted_portfolio=True`` the two legs are split by the
        pair's beta hedge ratio (w2 = -beta·w1) instead of 50/50, so the
        position is dollar beta-neutral; gross exposure and cash are unchanged.

    Action (discrete, algorithm="DQN"):
        Index into a discrete grid (0..n_actions-1) that spans the SAME
        [-1, 1] interval as the continuous algorithms. The grid is generated
        from ``config["RL"]["discrete_action_step"]`` (e.g. 0.1 → 21 actions
        -1.0, -0.9, …, 1.0). An explicit ``config["RL"]["discrete_actions"]``
        list, if provided, overrides the step-based grid.

    Reward (selectable via cfg_env["reward"]["type"]):
        "sharpe"  → differential Sharpe ratio  (default)
        "utility" → quadratic utility  x - (λ/2)x²
    """

    metadata = {"render_modes": []}

    # Action interval shared by ALL algorithms. The continuous Box uses
    # [ACTION_LOW, ACTION_HIGH]; the DQN discrete grid spans the same range.
    ACTION_LOW = -1.0
    ACTION_HIGH = 1.0

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        X: np.ndarray,
        R: np.ndarray,
        VOL: np.ndarray,
        tickers: list[str],
        lookback: int,
        cfg_env: dict,
        frequency: str = "1m",
        algorithm: str = "PPO",
        pair_ids: Optional[np.ndarray] = None,
        n_pairs_total: Optional[int] = None,
        episode_segments: Optional[list] = None,
    ):
        super().__init__()

        # Core data.
        # X is (samples, 1, n_features, lookback): each sample already belongs to
        # exactly one (pair, interval), so the second axis is a single slot. Pair
        # identity is carried separately via ``pair_ids`` (one int per sample).
        self.X = X
        self.R = R                 # (samples, 2)  [asset1_ret, asset2_ret]
        self.VOL = VOL             # (samples, 1)
        self.tickers = tickers
        self.lookback = lookback
        self.cfg = cfg_env
        self.frequency = frequency

        # X feature slot (always 0; X carries a single pair per sample).
        self._x_slot = 0
        self.n_features = X.shape[2]
        self.n_assets = 2
        self.include_cash = cfg_env.get("include_cash", True)
        self.algorithm = algorithm.upper()

        # ----- Per-step return clip -----
        # Bound each asset's per-step log return before it reaches the portfolio,
        # so a glitchy bar (the 1m tensors carry log returns up to ~|4|, an ~80x
        # move) can't spike equity. Scalar => same for all frequencies; dict =>
        # keyed by frequency with a "default" fallback. Tight for fast bars.
        rc = cfg_env.get("return_clip", 0.1)
        if isinstance(rc, dict):
            rc = rc.get(self.frequency, rc.get("default", 0.1))
        self.return_clip = abs(float(rc))

        # ----- Beta-adjusted (hedge-ratio) position sizing -----
        # When enabled, the two legs are split by the pair's beta (read from the
        # feature tensor at ``beta_feature_index``) so the position is dollar
        # beta-neutral, instead of the default symmetric 1:1 split. ``beta_clip``
        # optionally caps |beta| to guard against pathological estimates.
        self.beta_adjusted = bool(cfg_env.get("beta_adjusted_portfolio", False))
        self.beta_feature_index = cfg_env.get("beta_feature_index", None)
        self.beta_clip = cfg_env.get("beta_clip", None)

        # ----- Pair identity -----
        # ``pair_ids[t]`` is the index (into the global pair ordering) of the pair
        # that sample ``t`` belongs to. When absent we fall back to a single
        # degenerate pair so older callers keep working.
        self.pair_ids = np.asarray(pair_ids).astype(np.int64) if pair_ids is not None else None
        self.n_pair_ids = int(n_pairs_total) if n_pairs_total else int(X.shape[1])
        # Backwards-compatible alias used by older callers / info dicts.
        self.n_pairs = self.n_pair_ids

        # ----- Episode segments -----
        # Each episode is confined to a single contiguous segment so it never
        # strides across a (pair, interval) boundary in the concatenated array.
        self.episode_segments = self._normalize_segments(episode_segments, len(R))

        # ----- Discrete action space (if using DQN) -----
        self.discrete_actions = None
        if self.algorithm == "DQN":
            cfg_rl = cfg_env.get("RL", {}) if isinstance(cfg_env, dict) else {}
            self.discrete_actions = self._build_discrete_actions(cfg_rl)

        # ----- Episode length -----
        ep_cfg = cfg_env.get("episode_length", None)
        if ep_cfg is not None:
            self.episode_length = int(ep_cfg)
        else:
            ep_map = cfg_env.get("episode_length_map", {})
            self.episode_length = int(ep_map.get(frequency, 2016))

        # ----- Observation space -----
        market_obs_dim = self.n_features * lookback
        position_obs_dim = 3                    # [w_asset1, w_asset2, w_cash]
        pair_id_dim = self.n_pairs              # one-hot pair identity
        obs_dim = market_obs_dim + position_obs_dim + pair_id_dim

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # ----- Action space: continuous or discrete -----
        if self.algorithm == "DQN" and self.discrete_actions is not None:
            self.action_space = spaces.Discrete(len(self.discrete_actions))
        else:
            self.action_space = spaces.Box(
                low=self.ACTION_LOW, high=self.ACTION_HIGH, shape=(1,), dtype=np.float32
            )

        # ----- Transaction costs -----
        tc = cfg_env.get("transaction_costs", {})
        self.taker_fee = tc.get("taker_bps", 0.0) / 1e4
        self.base_slippage = tc.get("base_slippage_bps", tc.get("slippage_bps", 0.0)) / 1e4
        self.vol_slippage_mult = tc.get("vol_slippage_multiplier", 0.0)

        # ----- Reward -----
        rew_cfg = cfg_env.get("reward", {})
        self.reward_type = rew_cfg.get("type", "sharpe")
        self.reward_clip = rew_cfg.get("reward_clip", 3.0)
        self.reward_scale = rew_cfg.get("reward_scale", 10000)

        # Differential Sharpe state
        self.sharpe_eta = rew_cfg.get("sharpe_eta", 0.01)
        self._A = 0.0   # running mean of returns
        self._B = 0.0   # running mean of squared returns

        # Quadratic utility fallback. Uses its OWN scale (not reward_scale): the
        # quadratic term squares the scaled return, so reward_scale=1e4 saturates
        # the clip almost immediately. utility_scale is chosen so a typical
        # per-bar return maps to |x| well below 2/lambda_utility (where the
        # penalty starts dominating the linear term).
        self.lambda_utility = rew_cfg.get("lambda_utility", 6.0)
        self.utility_scale = rew_cfg.get("utility_scale", 100.0)
        self.lambda_basic = rew_cfg.get("lambda_basic", 0.01)

        # ----- Internal state -----
        self.active_pair_idx = 0
        self.t = 0
        self.t_start = 0
        self.portfolio_value = 1.0
        self.w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.last_action = 0.0

        self.reset(seed=cfg_env.get("seed", 42))

    # ------------------------------------------------------------------
    # Action → weights
    # ------------------------------------------------------------------
    def _continuous_to_weights(self, action: float, beta: Optional[float] = None) -> np.ndarray:
        """Convert continuous action in [-1, 1] to portfolio weights.

        Default (``beta is None``): symmetric ±0.5 split — an implicit 1:1 hedge.

        Beta-adjusted (``beta`` finite): split the legs by the pair's hedge ratio
        so the position is dollar beta-neutral (``w2 = -beta * w1``), normalized
        so gross exposure stays ``|action|`` and cash stays ``1 - |action|`` —
        i.e. the SAME leverage as the symmetric case, just redistributed:

            w1 =  action / (1 + |beta|)
            w2 = -action * beta / (1 + |beta|)
        """
        action = float(np.clip(action, self.ACTION_LOW, self.ACTION_HIGH))
        if beta is not None and np.isfinite(beta):
            if self.beta_clip is not None:
                beta = float(np.clip(beta, -abs(self.beta_clip), abs(self.beta_clip)))
            denom = 1.0 + abs(beta)
            w1 = action / denom
            w2 = -action * beta / denom
        else:
            w1 = action * 0.5
            w2 = -action * 0.5
        cash = 1.0 - (abs(w1) + abs(w2))
        return np.array([w1, w2, cash], dtype=np.float64)

    def _beta_for(self, t: int) -> Optional[float]:
        """Raw pair beta at sample ``t`` (decision bar), or None when disabled."""
        if not self.beta_adjusted or self.beta_feature_index is None:
            return None
        bi = int(self.beta_feature_index)
        if not (0 <= bi < self.X.shape[2]):
            return None
        return float(self.X[t, self._x_slot, bi, -1])

    def _discrete_to_continuous(self, action_idx: int) -> float:
        """Convert discrete action index to continuous value [-1, 1]."""
        if self.discrete_actions is None:
            raise RuntimeError("Discrete actions not configured.")
        action_idx = int(np.clip(action_idx, 0, len(self.discrete_actions) - 1))
        return float(self.discrete_actions[action_idx])

    @classmethod
    def _build_discrete_actions(cls, cfg_rl: dict) -> np.ndarray:
        """
        Build the DQN discrete action grid.

        Priority:
          1. explicit ``cfg_rl["discrete_actions"]`` list (back-compat), else
          2. a uniform grid over [ACTION_LOW, ACTION_HIGH] with spacing
             ``cfg_rl["discrete_action_step"]`` (default 0.1).

        ``linspace`` is used so both endpoints (and 0.0, for an even step that
        divides the symmetric range) are hit exactly without float drift.
        """
        explicit = cfg_rl.get("discrete_actions")
        if explicit:
            return np.asarray(explicit, dtype=np.float32)
        step = float(cfg_rl.get("discrete_action_step", 0.1))
        if step <= 0:
            raise ValueError(f"discrete_action_step must be > 0, got {step}")
        span = cls.ACTION_HIGH - cls.ACTION_LOW
        n = int(round(span / step)) + 1
        if n < 2:
            raise ValueError(
                f"discrete_action_step={step} is too large for interval "
                f"[{cls.ACTION_LOW}, {cls.ACTION_HIGH}] (needs >= 2 actions)"
            )
        return np.linspace(cls.ACTION_LOW, cls.ACTION_HIGH, n).astype(np.float32)

    # ------------------------------------------------------------------
    # Episode segments
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_segments(segments, n_samples: int) -> list[tuple[int, int]]:
        """
        Normalize a list of ``(lo, hi)`` half-open index ranges.

        Each range marks a contiguous block of samples that belong to the same
        (pair, interval); episodes never cross a range boundary. When no
        segments are supplied the whole array is treated as one segment, which
        reproduces the original unconstrained behaviour.
        """
        if not segments:
            return [(0, int(n_samples))]
        out = []
        for seg in segments:
            lo, hi = int(seg[0]), int(seg[1])
            lo = max(0, lo)
            hi = min(int(n_samples), hi)
            if hi - lo >= 2:        # need at least one step (consume R[lo], advance)
                out.append((lo, hi))
        return out or [(0, int(n_samples))]

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _pair_id_for(self, t: int) -> int:
        """Global pair index of sample ``t`` (0 when no pair_ids supplied)."""
        if self.pair_ids is None:
            return 0
        return int(self.pair_ids[t])

    def _to_obs(self, t: int) -> np.ndarray:
        # Market features: (n_features, lookback) → flat. X holds one pair per
        # sample, so we always read the single feature slot.
        market = self.X[t, self._x_slot, :, :].reshape(-1).astype(np.float32)
        # Guard against non-finite tensor values (NaN/Inf) from upstream data.
        market = np.nan_to_num(market, nan=0.0, posinf=1e6, neginf=-1e6)
        # Portfolio weights
        position = np.nan_to_num(self.w.astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        # Pair identity (one-hot over the global pair ordering).
        pair_id = np.zeros(self.n_pair_ids, dtype=np.float32)
        pid = self._pair_id_for(t)
        if 0 <= pid < self.n_pair_ids:
            pair_id[pid] = 1.0
        obs = np.concatenate([market, position, pair_id])
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6)

    # ------------------------------------------------------------------
    # Reward functions
    # ------------------------------------------------------------------
    def _diff_sharpe_reward(self, net_return: float) -> float:
        """Differential Sharpe ratio (Moody & Saffell 1998)."""
        eta = self.sharpe_eta
        delta_A = net_return - self._A
        delta_B = net_return ** 2 - self._B

        denom = (self._B - self._A ** 2) ** 1.5
        if abs(denom) < 1e-12:
            # Variance estimate not yet established (first ~1-2 steps of an
            # episode). The differential Sharpe ratio is undefined here, so emit
            # a neutral reward rather than ``net_return * reward_scale`` — the
            # latter is ~10000x the steady-state scale and saturates the clip,
            # injecting a spurious spike at every episode start.
            reward = 0.0
        else:
            reward = (self._B * delta_A - 0.5 * self._A * delta_B) / denom

        # Update running statistics
        self._A += eta * delta_A
        self._B += eta * delta_B
        return reward

    def _utility_reward(self, net_return: float) -> float:
        """Quadratic utility: x - (λ/2) x²  (x scaled by utility_scale)."""
        x = net_return * self.utility_scale
        return x - (self.lambda_utility / 2.0) * (x ** 2)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        options = options or {}
        # Deterministic, full-coverage episode over one segment — used for
        # backtesting/evaluation so every step of the segment is traded.
        full_segment = bool(options.get("full_segment", False))

        if full_segment:
            seg_idx = int(options.get("segment_index", 0))
            seg_idx = max(0, min(seg_idx, len(self.episode_segments) - 1))
        else:
            # Pick a random segment so the whole episode stays inside one
            # contiguous (pair, interval) block.
            seg_idx = int(self.np_random.integers(0, len(self.episode_segments)))

        lo, hi = self.episode_segments[seg_idx]
        seg_len = hi - lo

        if full_segment:
            # Cover the entire segment from its first sample.
            ep_len = max(1, seg_len - 1)
            self.t = lo
        else:
            # Episode length is capped to what the segment can supply, then a
            # random start within the segment is chosen.
            ep_len = min(int(self.episode_length), seg_len - 1)
            if ep_len < 1:
                ep_len = 1
            # Latest start such that t_start + ep_len - 1 (last consumed index) < hi.
            hi_excl = hi - ep_len + 1
            if hi_excl <= lo + 1:
                self.t = lo
            else:
                self.t = int(self.np_random.integers(lo, hi_excl))

        self.t_start = self.t
        self._ep_len = ep_len
        self._seg_lo = lo
        self._seg_hi = hi
        # X feature slot is fixed; pair identity comes from pair_ids.
        self.active_pair_idx = self._x_slot

        # Reset portfolio
        self.portfolio_value = 1.0
        self.w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.last_action = 0.0

        # Reset differential Sharpe state
        self._A = 0.0
        self._B = 0.0

        return self._to_obs(self.t), {}

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action):
        # Pair currently being traded (constant within a segment).
        cur_pair = self._pair_id_for(self.t)

        # Convert action to continuous value
        if self.algorithm == "DQN" and self.discrete_actions is not None:
            # Discrete action: SB3 hands us an index (possibly wrapped in an
            # array); pull the scalar index and map it to its grid value.
            action = self._discrete_to_continuous(int(np.asarray(action).flat[0]))
        elif isinstance(action, np.ndarray):
            action = float(action.flat[0])
        else:
            action = float(action)

        # Target weights (optionally split by the pair's beta hedge ratio).
        beta_t = self._beta_for(self.t)
        w_target = self._continuous_to_weights(action, beta=beta_t)
        turnover = float(np.sum(np.abs(w_target[:2] - self.w[:2])))

        # Vol-dependent slippage
        pair_vol = float(self.VOL[self.t, 0]) if self.VOL.shape[1] == 1 else float(self.VOL[self.t, self.active_pair_idx])
        if not np.isfinite(pair_vol):
            pair_vol = 0.0
        slippage = self.base_slippage * (1.0 + pair_vol * self.vol_slippage_mult)
        trading_cost = (self.taker_fee + slippage) * turnover

        # Update weights
        self.w = w_target

        # Asset returns (clipped per-frequency; see self.return_clip)
        r1 = float(np.clip(self.R[self.t, 0], -self.return_clip, self.return_clip))
        r2 = float(np.clip(self.R[self.t, 1], -self.return_clip, self.return_clip))
        if not np.isfinite(r1):
            r1 = 0.0
        if not np.isfinite(r2):
            r2 = 0.0

        portfolio_log_ret = self.w[0] * r1 + self.w[1] * r2
        net_return = portfolio_log_ret - trading_cost

        # ----- Reward -----
        if self.reward_type == "sharpe":
            reward = self._diff_sharpe_reward(net_return)
        elif self.reward_type == "utility":
            reward = self._utility_reward(net_return)
        else:
            # basic: return - lambda * vol
            inst_vol = pair_vol * (abs(self.w[0]) + abs(self.w[1]))
            reward = (net_return * self.reward_scale) - self.lambda_basic * inst_vol

        reward = float(np.clip(reward, -self.reward_clip, self.reward_clip))
        if not np.isfinite(reward):
            reward = 0.0

        # Update portfolio value
        if not np.isfinite(net_return):
            net_return = 0.0
        self.portfolio_value *= math.exp(net_return)
        if not np.isfinite(self.portfolio_value):
            self.portfolio_value = 1.0
        self.last_action = action

        # Advance. The episode ends when it has run its (segment-capped) length,
        # when it reaches the end of the current segment, or the end of the array.
        self.t += 1
        steps_done = self.t - self.t_start
        terminated = (
            (steps_done >= self._ep_len)
            or (self.t >= self._seg_hi)
            or (self.t >= len(self.R) - 1)
        )
        truncated = False

        obs = self._to_obs(self.t) if not terminated else self._to_obs(self.t - 1)

        info = {
            "portfolio_value": self.portfolio_value,
            "total_leverage": float(np.sum(np.abs(self.w[:2]))),
            "turnover": turnover,
            "portfolio_log_ret": portfolio_log_ret,
            "net_return": net_return,
            "reward": reward,
            "action_taken": action,
            "pair_idx": cur_pair,
            "slippage_effective": slippage,
            "beta_used": float(beta_t) if beta_t is not None else float("nan"),
            "w_asset1": float(self.w[0]),
            "w_asset2": float(self.w[1]),
        }
        return obs, reward, terminated, truncated, info
