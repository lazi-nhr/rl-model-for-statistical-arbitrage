"""
Custom training callbacks:
  - SharpeEvalCallback:  evaluates on Sharpe ratio (not mean reward) and saves the best model
  - ActionStatsCallback: monitors action diversity to detect policy collapse early
  - PolicyCollapseCallback: stops training on degenerate actions
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

try:
    from stable_baselines3.common.vec_env import sync_envs_normalization
except Exception:  # pragma: no cover - older SB3 without the helper
    sync_envs_normalization = None


def _sync_eval_normalization(model, eval_env) -> None:
    """
    Copy the training env's normalization statistics onto the eval env.

    The validation env carries its own (frozen) VecNormalize, so without this
    the policy would be evaluated on observations normalized by stale/independent
    statistics. Safe no-op when either side is not normalized.
    """
    if sync_envs_normalization is None:
        return
    try:
        train_env = model.get_env()
        if train_env is not None and eval_env is not None:
            sync_envs_normalization(train_env, eval_env)
    except Exception:
        # Never let stats syncing break a training run.
        pass


# ---------------------------------------------------------------------------
# Metrics helper (duplicated here to avoid circular import; keep lightweight)
# ---------------------------------------------------------------------------

def _compute_sharpe(equity: list[float], ann_factor: float) -> float:
    """Annualized Sharpe from an equity list."""
    if len(equity) < 3:
        return 0.0
    ec = pd.Series(equity)
    ret = ec.pct_change().dropna()
    mu = ret.mean() * ann_factor
    sigma = ret.std() * math.sqrt(ann_factor)
    return mu / (sigma + 1e-12)


def _scalar_bool(x) -> bool:
    arr = np.asarray(x)
    if arr.size == 0:
        return False
    return bool(arr.reshape(-1)[0])


def _scalar_float(x) -> float:
    arr = np.asarray(x)
    if arr.size == 0:
        return 0.0
    return float(arr.reshape(-1)[0])


def _parse_step_result(result):
    """Parse gym/gymnasium step outputs for both Env and VecEnv."""
    if len(result) == 5:
        obs, reward, done, truncated, info = result
        done_flag = _scalar_bool(done) or _scalar_bool(truncated)
    else:
        obs, reward, done, info = result
        done_flag = _scalar_bool(done)

    if isinstance(info, (list, tuple)):
        info0 = info[0] if len(info) > 0 and isinstance(info[0], dict) else {}
    elif isinstance(info, dict):
        info0 = info
    else:
        info0 = {}

    return obs, _scalar_float(reward), done_flag, info0


# ============================================================================
# SharpeEvalCallback
# ============================================================================

class SharpeEvalCallback(BaseCallback):
    """
    Periodically runs full backtest episodes on a validation environment
    and saves the model that achieves the highest Sharpe ratio.

    Parameters
    ----------
    eval_env : gym.Env
        Validation environment (unwrapped or Monitor-wrapped).
    eval_freq : int
        Evaluate every ``eval_freq`` timesteps.
    n_eval_episodes : int
        Number of episodes per evaluation.
    best_model_save_path : str
        Directory to save the best model.
    ann_factor : float
        Annualization factor for Sharpe computation.
    log_path : str | None
        If set, write JSON lines of eval results.
    verbose : int
        Verbosity.
    """

    def __init__(
        self,
        eval_env,
        eval_freq: int = 14400,
        n_eval_episodes: int = 3,
        best_model_save_path: str = "./models",
        ann_factor: float = 365 * 24 * 60,
        log_path: str | None = None,
        verbose: int = 1,
        early_stopping: bool = False,
        patience: int = 5,
        min_delta: float = 0.0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.best_model_save_path = best_model_save_path
        self.ann_factor = ann_factor
        self.log_path = log_path

        self.best_sharpe = -np.inf
        self.eval_history: list[dict] = []

        # Early stopping (overfitting guard): stop when validation Sharpe fails
        # to improve by > min_delta for `patience` consecutive evaluations.
        self.early_stopping = bool(early_stopping)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self._evals_no_improve = 0
        # Trigger on elapsed timesteps (not n_calls) so the cadence is correct
        # regardless of the number of parallel envs.
        self._last_trigger = 0

        os.makedirs(best_model_save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_trigger < self.eval_freq:
            return True
        self._last_trigger = self.num_timesteps

        avg_sharpe, avg_reward, avg_fv = self.evaluate()

        record = {
            "timestep": self.num_timesteps,
            "sharpe_mean": avg_sharpe,
            "reward_mean": avg_reward,
            "final_value_mean": avg_fv,
        }
        self.eval_history.append(record)

        improved = avg_sharpe > self.best_sharpe + self.min_delta
        if improved:
            self.best_sharpe = avg_sharpe
            self._evals_no_improve = 0
            save_path = os.path.join(self.best_model_save_path, "best_sharpe_model")
            self.model.save(save_path)
        else:
            self._evals_no_improve += 1

        if self.verbose:
            tag = " ★ NEW BEST" if improved else f"  (no improve {self._evals_no_improve}/{self.patience})"
            msg = (
                f"\n{'='*60}\n"
                f"SHARPE EVAL @ step {self.num_timesteps:,}\n"
                f"  Avg Sharpe : {avg_sharpe:+.4f}{tag}\n"
                f"  Avg Reward : {avg_reward:+.4f}\n"
                f"  Avg FinalV : {avg_fv:.4f}\n"
                f"  Best Sharpe: {self.best_sharpe:+.4f}\n"
                f"{'='*60}\n"
            )
            sys.stdout.write(msg)
            sys.stdout.flush()

        self._log_record(record)

        # Early stopping: validation Sharpe has plateaued/degraded for `patience`
        # consecutive evals — the best checkpoint is already saved, so stop here
        # rather than continue into overfitting.
        if self.early_stopping and self.patience > 0 and self._evals_no_improve >= self.patience:
            sys.stdout.write(
                f"\n⏹  EARLY STOP @ step {self.num_timesteps:,}: validation Sharpe has not "
                f"improved for {self._evals_no_improve} evals (best={self.best_sharpe:+.4f}). "
                f"Stopping to avoid overfitting.\n"
            )
            sys.stdout.flush()
            return False

        return True

    # ------------------------------------------------------------------
    # Reusable evaluation (shared by the periodic trigger and interrupts)
    # ------------------------------------------------------------------

    def evaluate(self) -> tuple[float, float, float]:
        """Run ``n_eval_episodes`` full validation episodes on the current model.

        Returns ``(avg_sharpe, avg_reward, avg_final_value)``. Pure measurement —
        no best-model saving, logging, or early-stop bookkeeping — so it can be
        reused both by ``_on_step`` and by an external caller running a final
        eval on an interrupted model.
        """
        # Use train-consistent observation normalization for evaluation.
        _sync_eval_normalization(self.model, self.eval_env)

        sharpes = []
        mean_rewards = []
        final_values = []

        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            if isinstance(obs, tuple):
                obs = obs[0]

            equity = [1.0]
            ep_reward = 0.0
            done = False
            max_steps = 200_000

            for _ in range(max_steps):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, info = _parse_step_result(self.eval_env.step(action))

                ep_reward += reward
                pv = info.get("portfolio_value", equity[-1])
                equity.append(pv)

                if done:
                    break

            sharpes.append(_compute_sharpe(equity, self.ann_factor))
            mean_rewards.append(ep_reward)
            final_values.append(equity[-1])

        return (
            float(np.mean(sharpes)),
            float(np.mean(mean_rewards)),
            float(np.mean(final_values)),
        )

    def _log_record(self, record: dict) -> None:
        """Append one eval record to ``sharpe_eval.jsonl`` (no-op if no log_path)."""
        if not self.log_path:
            return
        import json
        os.makedirs(self.log_path, exist_ok=True)
        with open(os.path.join(self.log_path, "sharpe_eval.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")

    def evaluate_and_log(self, interrupted: bool = False) -> dict:
        """Run a final eval, append it to the jsonl log, and refresh the best
        checkpoint if it improved. Returns the record.

        Used by ``train_single`` to capture an interrupted run's current policy
        (a final Sharpe sweep + checkpoint) instead of discarding the progress
        made since the last periodic eval.
        """
        avg_sharpe, avg_reward, avg_fv = self.evaluate()
        record = {
            "timestep": int(self.num_timesteps),
            "sharpe_mean": avg_sharpe,
            "reward_mean": avg_reward,
            "final_value_mean": avg_fv,
        }
        if interrupted:
            record["interrupted"] = True
        self.eval_history.append(record)
        self._log_record(record)

        if avg_sharpe > self.best_sharpe + self.min_delta:
            self.best_sharpe = avg_sharpe
            self.model.save(os.path.join(self.best_model_save_path, "best_sharpe_model"))
        return record


# ============================================================================
# ActionStatsCallback
# ============================================================================

class ActionStatsCallback(BaseCallback):
    """Monitor action statistics during validation to detect collapse."""

    def __init__(
        self,
        eval_env,
        eval_freq: int = 14400,
        n_eval_episodes: int = 1,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.action_history: list[dict] = []
        self._last_trigger = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_trigger < self.eval_freq:
            return True
        self._last_trigger = self.num_timesteps

        _sync_eval_normalization(self.model, self.eval_env)

        all_actions = []
        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            if isinstance(obs, tuple):
                obs = obs[0]
            done = False
            for _ in range(10_000):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, done, info = _parse_step_result(self.eval_env.step(action))
                # Record the env's mapped action (continuous [-1, 1]). For DQN the
                # raw prediction is a grid index (0..N-1), so reading it directly
                # would put the stats on the wrong scale — use info["action_taken"].
                raw = float(action.flat[0]) if isinstance(action, np.ndarray) else float(action)
                all_actions.append(float(info.get("action_taken", raw)))
                if done:
                    break

        if not all_actions:
            return True

        arr = np.array(all_actions)
        rec = {
            "step": self.num_timesteps,
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
        self.action_history.append(rec)

        lines = [
            f"\nACTION STATS @ {self.num_timesteps:,}: "
            f"mean={rec['mean']:.4f} std={rec['std']:.4f} "
            f"[{rec['min']:.4f}, {rec['max']:.4f}]",
        ]
        if rec["std"] < 0.01:
            lines.append("  ⚠️  VERY LOW diversity — possible collapse!")
        elif rec["std"] < 0.05:
            lines.append("  ⚠️  Low diversity")

        sys.stdout.write("\n".join(lines) + "\n")
        sys.stdout.flush()
        return True


# ============================================================================
# PolicyCollapseCallback
# ============================================================================

class PolicyCollapseCallback(BaseCallback):
    """Stop training if actions become degenerate."""

    def __init__(
        self,
        eval_env,
        check_freq: int = 5000,
        action_std_threshold: float = 0.01,
        action_extreme_threshold: float = 0.99,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.check_freq = check_freq
        self.action_std_threshold = action_std_threshold
        self.action_extreme_threshold = action_extreme_threshold
        self._last_trigger = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_trigger < self.check_freq:
            return True
        self._last_trigger = self.num_timesteps

        _sync_eval_normalization(self.model, self.eval_env)

        obs = self.eval_env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]

        actions = []
        for _ in range(100):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, done, info = _parse_step_result(self.eval_env.step(action))
            # Use the env's mapped action so DQN (grid index) is on the same
            # [-1, 1] scale as PPO/SAC; otherwise |mean| trivially exceeds the
            # extreme threshold and falsely trips a collapse stop.
            raw = float(action.flat[0]) if isinstance(action, np.ndarray) else float(action)
            actions.append(float(info.get("action_taken", raw)))
            if done:
                obs = self.eval_env.reset()
                if isinstance(obs, tuple):
                    obs = obs[0]

        arr = np.array(actions)
        std = arr.std()
        mean = arr.mean()

        collapse = std < self.action_std_threshold or abs(mean) > self.action_extreme_threshold

        if collapse:
            msg = (
                f"\n⚠️  POLICY COLLAPSE @ step {self.num_timesteps:,}  "
                f"mean={mean:.4f} std={std:.4f}\n"
            )
            sys.stdout.write(msg)
            sys.stdout.flush()
            return False  # stop training

        return True


# ============================================================================
# EntropyAnnealCallback
# ============================================================================

class EntropyAnnealCallback(BaseCallback):
    """
    Linearly anneal PPO's entropy coefficient from ``start`` to ``end`` over
    training.

    SB3's PPO takes ``ent_coef`` as a fixed float (no schedule argument, unlike
    learning_rate/clip_range), so we mutate ``model.ent_coef`` directly — PPO
    reads it fresh on every update. High constant entropy keeps injecting
    exploration noise late in training and prevents the policy from sharpening;
    decaying it lets the policy commit once it has explored. PPO only.
    """

    def __init__(self, start: float, end: float, verbose: int = 0):
        super().__init__(verbose)
        self.start = float(start)
        self.end = float(end)
        self._total = 1

    def _on_training_start(self) -> None:
        self._total = max(1, int(getattr(self.model, "_total_timesteps", 1) or 1))
        self.model.ent_coef = self.start

    def _on_step(self) -> bool:
        frac = min(1.0, self.num_timesteps / self._total)
        self.model.ent_coef = self.start + (self.end - self.start) * frac
        return True
