"""
backtest.py — Backtesting, metrics computation, and plotting utilities.
"""

from __future__ import annotations

import glob
import math
import os
import pickle
import re
from typing import Optional

import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

try:
    from config import ANNUALIZATION
except ImportError:
    ANNUALIZATION = {
        "1m": 365 * 24 * 60,
        "5m": 365 * 24 * 12,
        "15m": 365 * 24 * 4,
        "30m": 365 * 24 * 2,
        "1h": 365 * 24,
        "1d": 365,
    }


# ---------------------------------------------------------------------------
# Annualization
# ---------------------------------------------------------------------------

def annualize_factor(sampling: str) -> float:
    return ANNUALIZATION.get(sampling, 365 * 24)


def _freq_timedelta(freq) -> pd.Timedelta:
    """Parse a frequency string ('1m', '5m', '30m', '1h') to a Timedelta.

    Here 'm' means MINUTES (the bar size), matching the rest of the pipeline.
    """
    s = str(freq).strip().lower()
    m = re.fullmatch(r"(\d+)\s*m", s)
    if m:
        return pd.Timedelta(minutes=int(m.group(1)))
    try:
        return pd.Timedelta(s)
    except Exception:
        return pd.Timedelta(minutes=1)


def _calendar_days_x(timestamps, freq) -> np.ndarray:
    """Per-step x in 'trading days', one unit per (pair, day) episode.

    A stitched equity curve concatenates many one-trading-day episodes. The model
    holds a position for one bar (= ``freq`` of wall-clock) between decisions, so
    a full episode is one trading day no matter the bar size — i.e. the calendar
    time traded is the SAME across frequencies. This maps each contiguous episode
    (detected from the per-step timestamps: a break is any gap that isn't exactly
    one ``freq`` step) onto the interval ``[k, k+1)``. The total span equals the
    number of episodes, so 1m / 5m / 30m curves over the same episodes align.
    """
    ts = pd.DatetimeIndex(timestamps)
    n = len(ts)
    if n <= 1:
        return np.zeros(n)
    step = _freq_timedelta(freq).value  # nanoseconds per bar
    diffs = ts.asi8[1:] - ts.asi8[:-1]
    new_seg = np.concatenate([[True], diffs != step])      # True at each episode start
    seg_id = np.cumsum(new_seg) - 1
    seg_starts = np.flatnonzero(new_seg)
    seg_len = np.diff(np.append(seg_starts, n)).astype(float)
    within = np.arange(n) - seg_starts[seg_id]
    return seg_id + within / np.maximum(seg_len[seg_id], 1.0)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    equity_curve: pd.Series,
    sampling: str,
    turnover_series: Optional[pd.Series] = None,
    actions: Optional[pd.Series] = None,
    rewards: Optional[pd.Series] = None,
    flat_threshold: float = 0.05,
) -> dict:
    """Compute portfolio performance + (optional) action-distribution metrics.

    ``FinalValue`` is the ending equity as a fraction of starting capital (1.30 =
    +30%). When ``actions`` is given, action statistics are added so a collapsed
    "do-nothing" policy (mean ~0, tiny std, ~all flat) is visible at a glance;
    ``flat_threshold`` is the |action| below which a step counts as flat/cash.
    """
    ret = equity_curve.pct_change().dropna()
    ann = annualize_factor(sampling)
    mu = ret.mean() * ann
    sigma = ret.std() * math.sqrt(ann)
    sharpe = mu / (sigma + 1e-12)

    downside = ret[ret < 0].std() * math.sqrt(ann)
    sortino = mu / (downside + 1e-12)

    if len(equity_curve) > 1:
        if isinstance(equity_curve.index, pd.DatetimeIndex):
            dt = (equity_curve.index[-1] - equity_curve.index[0]).total_seconds() / (365 * 24 * 3600)
        else:
            dt = len(equity_curve) / ann
        dt = max(float(dt), 1e-12)
        cagr = (equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / dt) - 1
    else:
        cagr = 0.0

    cummax = equity_curve.cummax()
    maxdd = float((equity_curve / cummax - 1).min())
    calmar = mu / (abs(maxdd) + 1e-12)
    hit = float((ret > 0).mean())
    turnover = float(turnover_series.mean()) if turnover_series is not None and len(turnover_series) > 0 else np.nan
    final_value = float(equity_curve.iloc[-1]) if len(equity_curve) > 0 else np.nan

    out = {
        "FinalValue": final_value,        # ending equity as a fraction (1.30 = +30%)
        "CAGR": cagr,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDrawdown": maxdd,
        "Calmar": calmar,
        "Volatility": sigma,
        "Turnover": turnover,
        "HitRatio": hit,
    }

    # ----- Action distribution (how much the policy actually trades) -----
    a = np.asarray(actions, dtype=float).ravel() if actions is not None else np.array([])
    a = a[np.isfinite(a)]
    if a.size:
        thr = float(flat_threshold)
        out.update({
            "ActionMean": float(np.mean(a)),
            "ActionStd": float(np.std(a)),
            "ActionMedian": float(np.median(a)),
            "ActionAbsMean": float(np.mean(np.abs(a))),   # avg position size taken
            "PctLong": float(np.mean(a > thr)),
            "PctShort": float(np.mean(a < -thr)),
            "PctFlat": float(np.mean(np.abs(a) <= thr)),  # ~cash / no-trade fraction
        })
    else:
        for k in ("ActionMean", "ActionStd", "ActionMedian", "ActionAbsMean",
                  "PctLong", "PctShort", "PctFlat"):
            out[k] = np.nan

    # ----- Reward metrics (the per-step training objective on the test set) -----
    rw = np.asarray(rewards, dtype=float).ravel() if rewards is not None else np.array([])
    rw = rw[np.isfinite(rw)]
    if rw.size:
        out.update({
            "RewardMean": float(np.mean(rw)),                       # avg per-step reward
            "RewardStd": float(np.std(rw)),
            "RewardSum": float(np.sum(rw)),                         # total accumulated reward
            "RewardMedian": float(np.median(rw)),
            "RewardPerStepSharpe": float(np.mean(rw) / (np.std(rw) + 1e-12)),
        })
    else:
        for k in ("RewardMean", "RewardStd", "RewardSum", "RewardMedian", "RewardPerStepSharpe"):
            out[k] = np.nan
    return out


# ---------------------------------------------------------------------------
# Observation normalization for evaluation
# ---------------------------------------------------------------------------

class NormalizeObsWrapper(gym.ObservationWrapper):
    """
    Apply saved ``VecNormalize`` observation statistics to a single env.

    Training wraps the env in ``VecNormalize`` (zero-mean/unit-var obs); the
    policy is trained on those normalized inputs. At evaluation time we are not
    inside a VecNormalize, so we replay the *saved* statistics here, otherwise
    the policy sees out-of-distribution raw observations.
    """

    def __init__(self, env, obs_rms, clip_obs: float = 10.0, epsilon: float = 1e-8):
        super().__init__(env)
        self.obs_rms = obs_rms
        self.clip_obs = float(clip_obs)
        self.epsilon = float(epsilon)

    def observation(self, observation):
        norm = (observation - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon)
        return np.clip(norm, -self.clip_obs, self.clip_obs).astype(np.float32)


def load_obs_normalizer(model_path: str):
    """
    Find the ``*_vecnorm.pkl`` saved next to ``model_path`` and return a
    ``(obs_rms, clip_obs, epsilon)`` tuple, or ``None`` if not found.
    """
    search_dir = os.path.dirname(model_path)
    cands = sorted(glob.glob(os.path.join(search_dir, "*_vecnorm.pkl")))
    if not cands:
        return None
    # Prefer the vecnorm whose stem matches the model file (e.g.
    # best_model.zip -> best_model_vecnorm.pkl) so a best
    # checkpoint loads ITS normalization rather than the end-of-training stats.
    # Falls back to the first available for older models without a matched file.
    stem = os.path.splitext(os.path.basename(model_path))[0]
    preferred = os.path.join(search_dir, f"{stem}_vecnorm.pkl")
    pick = preferred if os.path.exists(preferred) else cands[0]
    try:
        with open(pick, "rb") as f:
            vec_normalize = pickle.load(f)
        return (
            vec_normalize.obs_rms,
            getattr(vec_normalize, "clip_obs", 10.0),
            getattr(vec_normalize, "epsilon", 1e-8),
        )
    except Exception:
        return None


def maybe_normalize_env(env, model_path: str | None):
    """Wrap ``env`` with saved obs normalization when stats are available."""
    if not model_path:
        return env
    stats = load_obs_normalizer(model_path)
    if stats is None:
        print(f"  ⚠️  No VecNormalize stats found near {model_path}; "
              "evaluating on RAW observations (results may be unreliable).")
        return env
    obs_rms, clip_obs, epsilon = stats
    return NormalizeObsWrapper(env, obs_rms, clip_obs=clip_obs, epsilon=epsilon)


# ---------------------------------------------------------------------------
# Backtest runner
# ---------------------------------------------------------------------------

def backtest_env(
    env,
    model=None,
    include_leverage: bool = False,
    include_returns: bool = False,
    include_reward: bool = False,
    reset_options: dict | None = None,
):
    """
    Run a full episode through ``env`` using ``model`` (or cash if None).

    Returns ``(equity_curve, turnover)`` by default; ``include_leverage`` adds
    ``(leverage, actions)``; ``include_returns`` appends the per-step portfolio
    log-return; ``include_reward`` instead appends the per-step env reward (the
    training objective), as ``(equity, turnover, leverage, actions, reward)``.
    """
    unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env
    obs, _ = env.reset(options=reset_options) if reset_options else env.reset()

    pv, turns, levs, actions, rets, rewards = [], [], [], [], [], []

    total_steps = len(unwrapped.R) - 1

    for _ in range(total_steps):
        if model is None:
            action = np.array([0.0])
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, reward, done, _, info = env.step(action)
        pv.append(info["portfolio_value"])
        turns.append(info["turnover"])
        levs.append(info.get("total_leverage", 0.0))
        actions.append(info.get("action_taken", action.flat[0] if isinstance(action, np.ndarray) else action))
        rets.append(info.get("portfolio_log_ret", 0.0))
        rewards.append(float(info.get("reward", reward)))

        if done:
            break

    idx = pd.RangeIndex(len(pv))
    ec = pd.Series(pv, index=idx)
    to = pd.Series(turns, index=idx)
    lev = pd.Series(levs, index=idx)
    act = pd.Series(actions, index=idx)
    ret = pd.Series(rets, index=idx)
    rew = pd.Series(rewards, index=idx)

    if include_reward:
        return ec, to, lev, act, rew
    if include_returns:
        return ec, to, lev, act, ret
    if include_leverage:
        return ec, to, lev, act
    return ec, to


def subsample_segments(segments, max_segments):
    """Evenly-spaced subset of ``segments`` capped at ``max_segments``.

    Returns all segments when ``max_segments`` is falsy/<=0 or already small
    enough. Otherwise picks ``max_segments`` indices spread uniformly across the
    ordered segment list (``np.linspace``), so the kept (pair, interval) blocks
    span the full range of pairs and dates rather than a contiguous prefix.

    Used to make large backtests (notably 1m, with millions of sequential bars)
    tractable: metrics become a representative estimate over the kept segments.
    Deterministic, so the model eval and the baselines select the SAME subset
    and stay directly comparable.
    """
    segs = list(segments)
    if not max_segments or max_segments <= 0 or len(segs) <= int(max_segments):
        return segs
    idx = np.unique(np.linspace(0, len(segs) - 1, int(max_segments)).round().astype(int))
    return [segs[i] for i in idx]


def resolve_max_segments(spec, frequency: str):
    """Resolve a per-frequency ``eval_max_segments`` setting to a scalar.

    ``spec`` may be an int (same cap for every frequency), ``None`` (no cap), or
    a per-frequency dict with an optional ``"default"`` key.
    """
    if isinstance(spec, dict):
        return spec.get(frequency, spec.get("default"))
    return spec


def backtest_segments(
    env_factory,
    segments,
    model=None,
    timestamps: pd.DatetimeIndex | None = None,
    progress_label: str | None = None,
    progress_every: float = 0.1,
    progress_cb=None,
):
    """
    Backtest each contiguous segment independently and stitch the per-step
    returns into one continuous equity curve.

    This is the correct way to evaluate the concatenated multi-(pair, interval)
    array: portfolio state and the differential-Sharpe statistics reset at every
    segment boundary, so a single episode never compounds across unrelated pairs
    or disjoint time windows.

    Parameters
    ----------
    env_factory : callable(lo, hi) -> gym.Env
        Builds a ready-to-run env over samples ``[lo, hi)`` (already wrapped with
        any observation normalization).
    segments : list[tuple[int, int]]
        Half-open ``(lo, hi)`` index ranges, e.g. from ``compute_segments``.
    model : RL model or None
        ``None`` runs the cash policy (action 0).
    timestamps : pd.DatetimeIndex, optional
        Per-sample timestamps; when given, per-step timestamps are returned for
        time-aligned plotting.

    Returns
    -------
    (equity_curve, turnover, leverage, actions, rewards, step_timestamps)
        ``rewards`` is the stitched per-step env reward (the training objective).
    """
    eq_factors, turns, levs, acts, rews, step_ts = [], [], [], [], [], []

    # Backtesting is sequential per bar (each obs carries the prior step's
    # position), so a large test set (e.g. 1m: many bars across all pair/day
    # segments) takes a while. Emit plain-text progress — matching the training
    # logs' style — rather than a tqdm bar, which can leave stray finished bars
    # lingering at 100% in notebooks. Set ``progress_label`` to enable; lines are
    # printed roughly every ``progress_every`` fraction of the work.
    seg_list = [(lo, hi) for lo, hi in segments if hi - lo >= 2]
    total_bars = sum(hi - lo for lo, hi in seg_list) or 1
    done_bars = 0
    next_tick = progress_every

    for seg_i, (lo, hi) in enumerate(seg_list):
        env = env_factory(lo, hi)
        ec, to, lev, act, rew = backtest_env(
            env, model=model, include_reward=True,
            reset_options={"full_segment": True},
        )
        try:
            env.close()
        except Exception:
            pass

        done_bars += (hi - lo)
        if (progress_label or progress_cb is not None) and done_bars / total_bars >= next_tick:
            if progress_label:
                print(f"    [backtest] {progress_label}: {100 * done_bars / total_bars:3.0f}% "
                      f"({seg_i + 1}/{len(seg_list)} segments, {done_bars:,}/{total_bars:,} bars)")
            if progress_cb is not None:
                try:
                    progress_cb(done_bars, total_bars)
                except Exception:
                    pass
            while next_tick <= done_bars / total_bars:
                next_tick += progress_every

        vals = ec.values
        if len(vals) == 0:
            continue
        prev = np.concatenate([[1.0], vals[:-1]])
        eq_factors.append(vals / prev)        # per-step gross factor
        turns.append(to.values)
        levs.append(lev.values)
        acts.append(act.values)
        rews.append(rew.values)
        if timestamps is not None:
            ts_seg = pd.DatetimeIndex(timestamps)[lo:hi]
            step_ts.append(np.asarray(ts_seg[1 : 1 + len(vals)]))

    if not eq_factors:
        empty = pd.Series(dtype=float)
        return empty, empty, empty, empty, empty, pd.DatetimeIndex([])

    equity = pd.Series(np.cumprod(np.concatenate(eq_factors)))
    turnover = pd.Series(np.concatenate(turns))
    leverage = pd.Series(np.concatenate(levs))
    actions = pd.Series(np.concatenate(acts))
    rewards = pd.Series(np.concatenate(rews))
    ts_out = (
        pd.DatetimeIndex(np.concatenate(step_ts))
        if (timestamps is not None and step_ts)
        else pd.DatetimeIndex([])
    )
    return equity, turnover, leverage, actions, rewards, ts_out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

# Font sizes for the evaluation figures, enlarged so the saved PDFs remain
# legible when scaled into an A4 thesis.
_FS_TITLE, _FS_LABEL, _FS_TICK, _FS_LEGEND = 22, 18, 16, 14


def _enlarge_fonts(ax):
    """Enlarge the title, axis-label, tick and legend fonts of ``ax`` for print."""
    if ax.get_title():
        ax.title.set_fontsize(_FS_TITLE)
        ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(_FS_LABEL)
    ax.yaxis.label.set_fontsize(_FS_LABEL)
    ax.tick_params(labelsize=_FS_TICK)
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(_FS_LEGEND)


# Cap on points drawn per curve. A 1m equity curve is ~420k points; rendering all
# of them (repeatedly, across every plot-tree node) is what makes the plotting
# step slow. Striding to a few thousand points is visually identical at print size.
_PLOT_MAX_POINTS = 3000


def _thin(x, y):
    """Stride a long (x, y) curve down to ~_PLOT_MAX_POINTS points for fast,
    legible rendering. The final point is always kept so the ending value of the
    equity/drawdown curve is exact."""
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(y)
    if n <= _PLOT_MAX_POINTS:
        return x, y
    step = max(1, n // _PLOT_MAX_POINTS)
    idx = np.arange(0, n, step)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    return x[idx], y[idx]


def plot_equity_curves(
    curves: dict[str, pd.Series],
    title: str = "Equity Curves",
    sampling: str | dict[str, str] = "1m",
    save_path: str | None = None,
    timestamps: dict[str, pd.DatetimeIndex] | None = None,
    x_axis: str = "days",
):
    """
    Plot named equity curves on one axis.

    Parameters
    ----------
    curves : dict[str, pd.Series]
        Mapping of label → equity curve Series.
    timestamps : dict[str, pd.DatetimeIndex], optional
        Mapping of label → timestamps. If provided, uses real time on x-axis.
    x_axis : {"days", "fraction"}
        "days" uses calendar/bar-derived trading days (the default). "fraction"
        normalizes every curve to 0–100% of its own length so curves from
        different frequencies (which stitch different numbers of (pair, day)
        episodes) align on a common axis — use this for cross-frequency overlays.
    """
    fig, ax = plt.subplots(figsize=(16, 6))

    # Determine common time reference if timestamps are provided
    if timestamps and x_axis != "fraction":
        all_ts = [ts for ts in timestamps.values()]
        if all_ts:
            common_start = min(ts.min() for ts in all_ts)

    for label, ec in curves.items():
        if x_axis == "fraction":
            x = np.linspace(0.0, 100.0, len(ec)) if len(ec) > 1 else np.zeros(len(ec))
            ax.plot(*_thin(x, ec.values), label=label, linewidth=2)
        elif (x_axis == "calendar" and timestamps and label in timestamps
              and len(timestamps[label]) == len(ec)):
            s = sampling[label] if isinstance(sampling, dict) and label in sampling else sampling
            if isinstance(s, dict):
                s = "1m"
            x = _calendar_days_x(timestamps[label], s)
            ax.plot(*_thin(x, ec.values), label=label, linewidth=2)
        elif timestamps and label in timestamps:
            ts = timestamps[label]
            # Convert timestamps to days since the earliest timestamp
            days = (ts - common_start).total_seconds() / (24 * 3600)
            # Ensure lengths match (timestamps may be 1 longer due to indexing)
            if len(days) != len(ec):
                min_len = min(len(days), len(ec))
                days = days[:min_len]
                ec_vals = ec.values[:min_len]
            else:
                ec_vals = ec.values
            ax.plot(*_thin(days, ec_vals), label=label, linewidth=2)
        else:
            # Fallback to bar-based x-axis
            s = sampling[label] if isinstance(sampling, dict) and label in sampling else sampling
            if isinstance(s, dict):
                s = "1m"
            bars_per_day = annualize_factor(str(s)) / 365
            days = np.arange(len(ec)) / bars_per_day
            ax.plot(*_thin(days, ec.values), label=label, linewidth=2)

    ax.axhline(1.0, color="gray", ls=":", alpha=0.4)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Test Progress (%)" if x_axis == "fraction" else "Trading Days")
    ax.set_ylabel("Portfolio Value")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.25)
    _enlarge_fonts(ax)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.show()
    plt.close(fig)


# Per-algorithm color families for the comparison plots. Each algorithm gets a
# sequential colormap; curves within an algorithm (e.g. different fees) get
# distinct shades from its mid-to-dark range — the pale low end is skipped so
# lines stay legible on white. Baselines (and anything unrecognized) use greys.
_ALGO_CMAP = {
    "PPO": "Greens",
    "SAC": "Blues",
    "DQN": "Purples",
    "BASELINE": "Greys",
}


def _algorithm_family(result: dict) -> str:
    """Map a result's ``algorithm`` field to a key in ``_ALGO_CMAP``."""
    fam = str(result.get("algorithm", "")).strip().upper()
    return fam if fam in _ALGO_CMAP else "BASELINE"


def _algorithm_palette(all_results: list[dict]) -> list:
    """RGBA colors parallel to ``all_results``, shaded by algorithm family.

    PPO -> greens, SAC -> blues, DQN -> purples, baselines/other -> greys.
    Multiple curves of the same algorithm get distinct shades (a lone curve sits
    at a fixed mid-dark tone) so every line stays individually readable.
    """
    families = [_algorithm_family(r) for r in all_results]
    totals: dict = {}
    for fam in families:
        totals[fam] = totals.get(fam, 0) + 1
    seen: dict = {}
    colors = []
    for fam in families:
        k = seen.get(fam, 0)
        seen[fam] = k + 1
        n = totals[fam]
        cmap = plt.get_cmap(_ALGO_CMAP[fam])
        frac = 0.7 if n == 1 else 0.45 + 0.45 * (k / (n - 1))  # mid..dark
        colors.append(cmap(frac))
    return colors


def _short_labels(all_results: list[dict]) -> list[str]:
    """Compact, metric-free legend labels showing only the dimensions that VARY
    across the plotted curves — constants are implied by the node title/folder,
    so e.g. a node where only freq/fee differ labels curves "30m · 5bps".

    Dims: algorithm, reward, beta, freq, fee, ts. Baseline rows keep their own
    descriptive ``model_name`` (e.g. "Cash (30m)"). If nothing varies among the
    model curves (a single model), a compact algo/reward/freq/fee label is used.
    """
    def _is_model(r):
        return bool(r.get("reward_type")) and str(r.get("algorithm", "")).upper() != "BASELINE"

    def _fmt(key, v):
        if v is None:
            return ""
        if key == "fee":
            return f"{float(v):g}bps"
        if key == "ts":
            s = str(v)[2:] if str(v).startswith("ts") else str(v)
            if s in ("_full", "full", ""):
                return "full"
            try:
                n = int(s)
                return f"{n // 1000}k" if n >= 1000 else str(n)
            except ValueError:
                return s
        return str(v)

    dims = [
        ("algorithm", lambda r: r.get("algorithm")),
        ("reward",    lambda r: r.get("reward_type")),
        ("beta",      lambda r: r.get("beta_name")),
        ("freq",      lambda r: r.get("frequency")),
        ("fee",       lambda r: r.get("fee_bps")),
        ("ts",        lambda r: r.get("ts_label")),
    ]
    models = [r for r in all_results if _is_model(r)]
    varying = [(k, g) for k, g in dims
               if len({g(r) for r in models if g(r) is not None}) > 1]
    fixed = [d for d in dims if d[0] in ("algorithm", "reward", "freq", "fee")]

    labels = []
    for r in all_results:
        if not _is_model(r):
            labels.append(str(r.get("model_name", "baseline")))
            continue
        parts = [_fmt(k, g(r)) for k, g in (varying or fixed)]
        lbl = " · ".join(p for p in parts if p)
        labels.append(lbl or str(r.get("model_name", "model")))
    return labels


def plot_comparison(
    all_results: list[dict],
    baseline_result: dict | None = None,
    sampling: str = "1m",
    save_dir: str | None = None,
    log_scale: str | bool = "auto",
    color_by_algorithm: bool = True,
    clip_y_outliers: bool = True,
    show: bool = True,
    name_prefix: str = "",
    x_axis: str = "days",
):
    """
    Multi-panel comparison: equity, drawdown, rolling actions.

    Each entry in ``all_results`` should have keys:
        model_name, equity_curve (pd.Series), actions (pd.Series), color, linestyle

    ``show`` (default True) controls whether the figures are displayed; pass
    False when batch-saving many plots (e.g. the per-run plot tree) so the
    notebook is not flooded with figures. ``name_prefix`` is prepended to the
    saved filenames (``<prefix>_equity_comparison.pdf`` etc.) so plots from
    different tree nodes are individually identifiable.

    ``color_by_algorithm`` (default True) shades every curve by its ``algorithm``
    field — PPO greens, SAC blues, DQN purples, baselines greys — overriding any
    per-result ``color``. Set False to honor the caller-provided ``color``.

    ``clip_y_outliers`` (default True) clamps the equity panel's y-top to the
    99.5th percentile when a lone value dwarfs the bulk (>3x) — so a single
    spike/glitch can't blow out the axis. Set False to always autoscale.

    ``log_scale`` controls the equity panel's y-axis:
        default — linear, shown as indexed performance (percent of starting
            capital, 1.0 = 100%), with the view floored at 0.
        True — log axis instead (only applied when every curve is strictly
            positive, since a log axis can't render <= 0).

    ``x_axis`` controls the shared x-axis:
        "calendar" — trading days where each (pair, day) episode counts as one
            day regardless of bar size, so curves at different frequencies align
            on the same calendar axis (needs per-result "timestamps"; falls back
            to "days" when absent). This is the temporally-correct comparison.
        "days"     — cumulative trading days (bars / bars-per-day). Meaningful
            within one frequency, but NOT comparable across frequencies: the
            curve stitches (pair, day) episodes whose bar-count differs per
            frequency (and loses a different lookback warm-up fraction each day).
        "fraction" — each curve normalized to 0–100% of its own length.
    """
    bars_per_day = annualize_factor(sampling) / 365

    def _xv(n, r=None):
        if x_axis == "calendar" and r is not None:
            ts = r.get("timestamps")
            if ts is not None and len(ts) == n:
                return _calendar_days_x(ts, r.get("frequency", sampling))
            # fall through to "days" when timestamps are missing/mismatched
        if x_axis == "fraction":
            return np.linspace(0.0, 100.0, n) if n > 1 else np.zeros(max(n, 0))
        return np.arange(n) / bars_per_day
    x_label = "Test Progress (%)" if x_axis == "fraction" else "Trading Days"

    # Resolve a color per result up front so all three panels stay consistent.
    if color_by_algorithm:
        palette = _algorithm_palette(all_results)
    else:
        palette = [r.get("color") for r in all_results]

    # Compact, metric-free legend labels (only the dims that vary across curves).
    labels = _short_labels(all_results)

    # --- equity ---
    fig1, ax = plt.subplots(figsize=(16, 6))
    eq_curves = [r["equity_curve"] for r in all_results]
    if baseline_result:
        eq_curves.append(baseline_result["equity_curve"])
    for i, r in enumerate(all_results):
        d = _xv(len(r["equity_curve"]), r)
        ax.plot(*_thin(d, r["equity_curve"].values), label=labels[i], color=palette[i], ls=r.get("linestyle", "-"), lw=2)
    if baseline_result:
        d = _xv(len(baseline_result["equity_curve"]), baseline_result)
        ax.plot(*_thin(d, baseline_result["equity_curve"].values), label=baseline_result["model_name"], color="gray", ls="--", lw=2)
    ax.axhline(1.0, color="gray", ls=":", alpha=0.4)
    # Y-axis: by default a LINEAR axis showing indexed performance as a percent
    # of starting capital (equity is indexed to 1.0 = 100%), with the view
    # floored at 0 so a model that dives negative is cut off rather than dragging
    # the axis. Pass log_scale=True to opt into a log axis instead (only valid
    # when every curve is strictly positive, since a log axis can't render <= 0).
    all_vals = np.concatenate([ec.values for ec in eq_curves if len(ec)]) if eq_curves else np.array([])
    pos_vals = all_vals[all_vals > 0]
    all_positive = bool(pos_vals.size) and pos_vals.size == all_vals.size
    if log_scale is True and all_positive:
        ax.set_yscale("log")
        ylabel = "Value (log scale)"
    else:
        ax.set_ylim(bottom=0)
        # Robust y-top: if a lone extreme value (e.g. a test-data glitch that
        # spikes a curve) dwarfs the bulk, clamp the view to a high percentile so
        # every normal curve stays readable. A merely-large genuine winner (max
        # only modestly above the bulk) is left in frame.
        if clip_y_outliers and pos_vals.size:
            p995 = float(np.percentile(pos_vals, 99.5))
            top = float(pos_vals.max())
            if top > 3.0 * max(p995, 1e-9):
                ax.set_ylim(top=p995 * 1.10)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        ylabel = "Indexed Performance (start = 100%)"
    ax.set_title("Portfolio Value", fontsize=14, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.25)
    _enlarge_fonts(ax)
    plt.tight_layout()
    _pfx = f"{name_prefix}_" if name_prefix else ""
    if save_dir:
        fig1.savefig(f"{save_dir}/{_pfx}equity_comparison.pdf", bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig1)

    # --- drawdown ---
    fig2, ax = plt.subplots(figsize=(16, 5))
    for i, r in enumerate(all_results):
        ec = r["equity_curve"]
        dd = (ec / ec.cummax() - 1) * 100
        d = _xv(len(dd), r)
        ax.plot(*_thin(d, dd.values), label=labels[i], color=palette[i], lw=2)
    if baseline_result:
        ec = baseline_result["equity_curve"]
        dd = (ec / ec.cummax() - 1) * 100
        d = _xv(len(dd), baseline_result)
        ax.plot(*_thin(d, dd.values), label=baseline_result["model_name"], color="gray", ls="--", lw=2)
    ax.axhline(0, color="black", lw=1, alpha=0.5)
    ax.set_title("Drawdown (%)", fontsize=14, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    _enlarge_fonts(ax)
    plt.tight_layout()
    if save_dir:
        fig2.savefig(f"{save_dir}/{_pfx}drawdown_comparison.pdf", bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig2)

    # --- actions ---
    fig3, ax = plt.subplots(figsize=(16, 5))
    roll_win = max(1, int(bars_per_day))  # 1-day rolling mean
    for i, r in enumerate(all_results):
        act = r.get("actions")
        if act is None:
            continue
        rm = act.rolling(window=roll_win, min_periods=1).mean()
        d = _xv(len(rm), r)
        ax.plot(*_thin(d, rm.values), label=labels[i], color=palette[i], lw=2)
    ax.axhline(0, color="black", lw=1.5, alpha=0.5, label="Neutral")
    ax.set_ylim(-1.1, 1.1)
    ax.set_title("Trading Actions (1-day rolling mean)", fontsize=14, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Action")
    ax.legend()
    ax.grid(True, alpha=0.25)
    _enlarge_fonts(ax)
    plt.tight_layout()
    if save_dir:
        fig3.savefig(f"{save_dir}/{_pfx}actions_comparison.pdf", bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig3)


# ---------------------------------------------------------------------------
# Per-run plot tree
# ---------------------------------------------------------------------------

def save_run_plot_tree(
    results: list[dict],
    run_dir: str,
    levels=("beta_name", "reward_type", "algorithm", "frequency"),
    sampling_key: str = "frequency",
    show: bool = False,
    **plot_kwargs,
):
    """Save an aggregate comparison plot at every node of a nested hierarchy.

    The hierarchy is ``<beta>/<reward>/<algorithm>/<frequency>`` by default
    (``levels``). For each prefix of ``levels`` that at least one result matches,
    a folder is created under ``run_dir`` and :func:`plot_comparison` saves an
    aggregate plot there comparing every model in that subtree — e.g.
    ``standard/utility/PPO/`` gets a plot of all standard-weight, utility-reward,
    PPO models across all frequencies/fees, and ``standard/sharpe/SAC/5m/`` a
    plot of just the 5m SAC sharpe models. Only nodes with >=1 model are made.

    Each result must carry the ``levels`` keys plus the usual plot fields
    (``model_name``, ``equity_curve``, ``actions``). Returns a list of
    ``(folder, n_models)`` tuples describing what was written.
    """
    from collections import defaultdict

    os.makedirs(run_dir, exist_ok=True)

    # Group results under every prefix of the level hierarchy.
    groups: dict[tuple, list] = defaultdict(list)
    skipped = 0
    for r in results:
        if any(r.get(k) in (None, "") for k in levels):
            skipped += 1
            continue
        key = tuple(str(r[k]) for k in levels)
        for depth in range(1, len(levels) + 1):
            groups[key[:depth]].append(r)

    if skipped:
        print(f"  [plot-tree] {skipped} result(s) skipped (missing one of {levels}).")

    written = []
    for prefix in sorted(groups):
        group = groups[prefix]
        node_dir = os.path.join(run_dir, *prefix)
        os.makedirs(node_dir, exist_ok=True)
        # Annualization x-axis uses the node's frequency when unambiguous (leaf
        # level); for mixed-frequency nodes pick the finest present so the
        # trading-days axis stays monotonic (the overlay is approximate there).
        freqs = sorted({str(r.get(sampling_key)) for r in group if r.get(sampling_key)})
        sampling = freqs[0] if len(freqs) == 1 else (freqs[0] if freqs else "1m")
        name = "_".join(prefix)
        try:
            plot_comparison(
                group, sampling=sampling, save_dir=node_dir,
                name_prefix=name, show=show, **plot_kwargs,
            )
            written.append((node_dir, len(group)))
        except Exception as e:
            print(f"  [plot-tree] failed for {name}: {type(e).__name__}: {e}")
    print(f"  [plot-tree] wrote {len(written)} node plot(s) under {run_dir}")
    return written
