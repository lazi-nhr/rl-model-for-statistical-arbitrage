"""
train.py — Training pipeline utilities.

Provides functions to:
  - create_model: build PPO, SAC, or DQN model with CNN feature extractor + VecNormalize
  - train_single: train one model for a given (fee, frequency) config
  - train_multi_fee: sweep over fee structures
  - train_multi_frequency: sweep over frequencies (and optionally fees)

Hyperparameter notes:
  - PPO: on-policy, requires n_steps, n_epochs, gae_lambda, clip_range
  - SAC: off-policy, requires buffer_size, learning_starts, tau, train_freq, gradient_steps
  - DQN: off-policy discrete, requires buffer_size, exploration_fraction, target_update_interval
"""

from __future__ import annotations

import atexit
import gc
import json
import os
import shutil
import sys
import tempfile
from copy import deepcopy

import numpy as np
from stable_baselines3 import PPO, SAC, DQN
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from ..envs.stat_arb_env import StatArbEnv
from ..features.tensor_builder import WindowedX
from ..models.feature_extractors import CNNFeatureExtractor
from .callbacks import SharpeEvalCallback, ActionStatsCallback, PolicyCollapseCallback, EntropyAnnealCallback

# Re-export ANNUALIZATION from config (imported by callers)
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


def _resolve_timesteps(cfg_rl: dict, frequency: str) -> int:
    """Training length in environment steps.

    The budget is measured in ``epochs`` (1 epoch = 1 day of bars); the per-
    frequency step count is ``epochs * bars_per_day(frequency)`` — 1m -> 1440,
    5m -> 288, 30m -> 48 — so coarser frequencies get proportionally fewer steps
    for the same calendar coverage.

    Resolution order (first match wins):
      1. ``cfg_rl["timesteps"]`` — explicit absolute override (smoke test).
      2. ``cfg_rl["epochs_by_algo"][ALGO][frequency or "default"]`` — per-algorithm
         budget. On-policy PPO is sample-inefficient and needs a large step
         budget; off-policy SAC/DQN are sample-efficient but heavy per step (a
         gradient update every few env steps, single-env collection), so the same
         budget is both wasteful and far slower in wall-clock. Giving them their
         own (smaller) budget is what keeps the grid balanced.
      3. ``cfg_rl["epochs_by_freq"][frequency]`` — per-frequency override.
      4. ``cfg_rl["epochs"]`` — flat default.
    """
    explicit = cfg_rl.get("timesteps")
    if explicit:
        return int(explicit)

    algo = str(cfg_rl.get("algorithm", "PPO")).upper()
    by_algo = (cfg_rl.get("epochs_by_algo") or {}).get(algo, {})
    epochs_by_freq = cfg_rl.get("epochs_by_freq") or {}

    if frequency in by_algo:
        epochs = float(by_algo[frequency])
    elif "default" in by_algo:
        epochs = float(by_algo["default"])
    elif frequency in epochs_by_freq:
        epochs = float(epochs_by_freq[frequency])
    else:
        epochs = float(cfg_rl.get("epochs", 1000))

    bars_per_day = ANNUALIZATION.get(frequency, 365 * 24 * 60) / 365.0
    return max(1, int(round(epochs * bars_per_day)))


def _resolve_n_envs(cfg_rl: dict, algorithm: str) -> int:
    """
    Decide how many parallel env workers to use.

    Parallel collection is enabled for PPO only (on-policy benefits most;
    off-policy SAC/DQN are replay-buffer bound and gain little). ``"auto"``
    picks min(cpu-2, 6) and then bounds it by free RAM, assuming ~150 MB of
    private interpreter overhead per spawned worker (the tensors themselves are
    shared via read-only memmaps, so they cost ~0 extra per worker).
    """
    if algorithm != "PPO":
        return 1
    n = cfg_rl.get("n_envs", 1)
    if isinstance(n, str) and n.lower() == "auto":
        cpu = os.cpu_count() or 4
        n = max(1, min(cpu - 2, 6))
        try:
            import psutil
            avail = psutil.virtual_memory().available
            mem_cap = max(1, int((avail * 0.5) // (150 * 1024 * 1024)))
            n = min(n, mem_cap)
        except Exception:
            pass
    return max(1, int(n))


def _sweep_stale_tmpdirs(prefixes=("rl_grid_", "rl_shared_"), verbose: bool = False):
    """Remove leftover shared-tensor temp dirs from previously crashed runs.

    ``train_grid_parallel`` / ``make_vec_env`` register an ``atexit`` cleanup for
    the memmap dirs they create, but ``atexit`` does not fire on hard crashes,
    ``SIGKILL``, or OOM kills — so each aborted run can leak 10+ GB to ``$TMPDIR``
    and eventually fill the disk (``OSError: [Errno 28] No space left on device``).

    Call this at startup to self-heal: any matching dir that is *not* currently
    held open by a live process is removed. We skip dirs with open file handles
    (a concurrent run's memmaps) so this is safe to run while other trainings are
    in flight; on platforms without ``lsof`` we fall back to age (>1h old).
    """
    import glob
    import subprocess
    import time

    tmproot = tempfile.gettempdir()
    freed = 0
    for prefix in prefixes:
        for d in glob.glob(os.path.join(tmproot, prefix + "*")):
            if not os.path.isdir(d):
                continue
            try:
                in_use = False
                try:
                    # Non-empty lsof output => some process holds a handle here.
                    out = subprocess.run(
                        ["lsof", "+D", d],
                        capture_output=True, text=True, timeout=10,
                    )
                    in_use = bool(out.stdout.strip())
                except (FileNotFoundError, subprocess.TimeoutExpired):
                    # No lsof (or it hung): fall back to a 1h age guard so we
                    # never yank a dir a sibling run just created.
                    in_use = (time.time() - os.path.getmtime(d)) < 3600
                if in_use:
                    continue
                size = sum(
                    os.path.getsize(os.path.join(r, f))
                    for r, _, fs in os.walk(d) for f in fs
                    if os.path.exists(os.path.join(r, f))
                )
                shutil.rmtree(d, ignore_errors=True)
                freed += size
                if verbose:
                    print(f"[sweep] removed stale {d} ({size / 1e9:.1f} GB)")
            except OSError:
                continue
    if verbose and freed:
        print(f"[sweep] reclaimed {freed / 1e9:.1f} GB of stale temp data")
    return freed


def release_training_memory(verbose: bool = True):
    """Reclaim memory/disk after a training run.

    Training spawns worker processes and materializes multi-GB shared memmaps;
    once it returns, the parent kernel can still hold: torch's CUDA/MPS allocator
    cache, freed-but-not-collected Python objects (models, replay buffers), and
    leftover scratch dirs from any worker that crashed. This collapses all three
    so RAM/disk don't stay pinned in a long-lived notebook kernel. Safe to call
    anytime; returns bytes of stale temp data reclaimed.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available() and hasattr(torch, "mps") \
                and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass
    freed = _sweep_stale_tmpdirs(verbose=verbose)
    gc.collect()
    if verbose:
        try:
            import psutil
            avail = psutil.virtual_memory().available / 1e9
            print(f"[cleanup] memory released; {avail:.1f} GB RAM now available")
        except Exception:
            print("[cleanup] memory released (gc + torch cache + temp sweep)")
    return freed


def _materialize_shared(arrays: dict, tmpdir: str):
    """Write arrays to read-only-able memmap files; return (paths, shapes, dtypes, meta).

    Plain ndarrays are written as a single memmap each. A :class:`WindowedX`
    (the lazy state tensor) is written as its COMPACT components — the feature
    panel ``F`` once plus the per-sample ``win_start`` index — NOT the expanded
    windows (``np.asarray(windowed)`` would re-materialize ~150-200 GB at 1m).
    The panel is deduplicated by identity, so train/val views that share one
    underlying ``F`` write it a single time. ``meta[key]`` records how to reopen
    each entry: ``("plain",)`` or ``("windowed", f_key, win_key, lookback)``.
    """
    paths, shapes, dtypes, meta = {}, {}, {}, {}
    f_by_id = {}   # id(F) -> f_key, so shared panels are written only once

    def _write(name, arr):
        arr = np.asarray(arr)
        p = os.path.join(tmpdir, f"shared_{name}.dat")
        mm = np.memmap(p, dtype=arr.dtype, mode="w+", shape=arr.shape)
        mm[:] = arr[:]
        mm.flush()
        del mm
        paths[name], shapes[name], dtypes[name] = p, arr.shape, str(arr.dtype)

    for key, a in arrays.items():
        if a is None:
            continue
        if isinstance(a, WindowedX):
            fid = id(a.F)
            f_key = f_by_id.get(fid)
            if f_key is None:
                f_key = f"{key}_F"
                _write(f_key, a.F)
                f_by_id[fid] = f_key
            win_key = f"{key}_WIN"
            _write(win_key, a.win_start)
            meta[key] = ("windowed", f_key, win_key, int(a.lookback))
        else:
            _write(key, a)
            meta[key] = ("plain",)
    return paths, shapes, dtypes, meta


def _open_shared(key, paths, shapes, dtypes, meta):
    """Reopen one entry written by :func:`_materialize_shared` as a read-only view.

    Returns ``None`` for absent keys, a read-only memmap for plain arrays, or a
    :class:`WindowedX` (compact panel + win index) for the windowed state tensor.
    """
    spec = (meta or {}).get(key)
    if spec is None:
        # Back-compat: a plain key with no meta entry.
        if key not in paths:
            return None
        return np.memmap(paths[key], dtype=dtypes[key], mode="r", shape=shapes[key])
    if spec[0] == "windowed":
        _, f_key, win_key, lookback = spec
        F = np.memmap(paths[f_key], dtype=dtypes[f_key], mode="r", shape=shapes[f_key])
        win = np.memmap(paths[win_key], dtype=dtypes[win_key], mode="r", shape=shapes[win_key])
        return WindowedX(F, np.asarray(win), lookback)
    return np.memmap(paths[key], dtype=dtypes[key], mode="r", shape=shapes[key])


class _MemmapEnvFactory:
    """
    Picklable env factory for ``SubprocVecEnv``.

    It closes over memmap file *paths* (plus shapes/dtypes and config) rather
    than the arrays themselves, so spawning a worker does not pickle/copy the
    multi-GB tensors. Each worker maps the same read-only files, so the data
    lives once in the OS page cache regardless of ``n_envs``.
    """

    def __init__(self, paths, shapes, dtypes, meta, tickers, lookback, cfg_env,
                 frequency, algorithm, n_pairs_total, episode_segments):
        self.paths = paths
        self.shapes = shapes
        self.dtypes = dtypes
        self.meta = meta
        self.tickers = tickers
        self.lookback = lookback
        self.cfg_env = cfg_env
        self.frequency = frequency
        self.algorithm = algorithm
        self.n_pairs_total = n_pairs_total
        self.episode_segments = episode_segments

    def _open(self, key):
        return _open_shared(key, self.paths, self.shapes, self.dtypes, self.meta)

    def __call__(self):
        X = self._open("X")
        R = self._open("R")
        V = self._open("V")
        pid = self._open("P")
        env = StatArbEnv(
            X, R, V, self.tickers, self.lookback, self.cfg_env,
            frequency=self.frequency, algorithm=self.algorithm,
            pair_ids=pid, n_pairs_total=self.n_pairs_total,
            episode_segments=self.episode_segments,
        )
        return Monitor(env, filename=None)


def _resolve_patience(spec, frequency: str, fallback: int = 5) -> int:
    """Resolve the early-stopping patience for a given frequency.

    ``spec`` may be a plain int (same for every frequency) or a per-frequency
    dict with an optional ``"default"`` key for unlisted frequencies.
    """
    if isinstance(spec, dict):
        val = spec.get(frequency, spec.get("default", fallback))
    else:
        val = spec
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return fallback


def _safe_replay_buffer_size(requested, timesteps, obs_dim, mem_fraction=0.4, mem_bytes=None):
    """
    Cap an off-policy replay buffer so it fits in RAM.

    Two bounds are applied:
      1. ``timesteps`` — a buffer can never hold more transitions than we will
         ever collect, so anything larger is pure waste.
      2. a memory budget — SB3 stores obs + next_obs (float32) per transition.
         If ``mem_bytes`` is given it is used directly as the buffer's RAM
         budget; otherwise we fall back to ``mem_fraction`` of currently-free
         RAM. Passing an absolute ``mem_bytes`` lets the grid orchestrator
         measure free RAM ONCE and divide it evenly across concurrent workers —
         avoiding the race where every worker reads ``available`` at its own
         spawn instant, each sees the full free RAM, and they collectively
         over-commit (SB3 pre-allocates the whole buffer up front).

    Falls back to the timesteps-only cap if no budget can be determined.
    """
    size = min(int(requested), int(timesteps))
    # SB3 stores, per transition: obs + next_obs (obs_dim float32 each) plus the
    # action, reward, done and timeout fields. Count a small allowance for those
    # scalar fields (+ array overhead) so the estimate is slightly conservative
    # rather than an under-count that could let concurrent buffers over-commit RAM.
    bytes_per = 2 * int(obs_dim) * 4 + 4 * 4 + 64   # obs + next_obs + (action,reward,done,timeout) + overhead
    try:
        if mem_bytes is not None:
            budget = int(mem_bytes)
        else:
            import psutil
            budget = int(psutil.virtual_memory().available * mem_fraction)
        max_by_mem = int(budget // bytes_per)
        if max_by_mem >= 1000:
            size = min(size, max_by_mem)
    except Exception:
        pass
    return max(int(size), 1000)


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def make_env(
    X: np.ndarray,
    R: np.ndarray,
    VOL: np.ndarray,
    tickers: list[str],
    lookback: int,
    cfg_env: dict,
    frequency: str = "1m",
    algorithm: str = "PPO",
    pair_ids: np.ndarray | None = None,
    n_pairs_total: int | None = None,
    episode_segments: list | None = None,
) -> StatArbEnv:
    """Create a Monitor-wrapped StatArbEnv."""
    env = StatArbEnv(
        X, R, VOL, tickers, lookback, cfg_env,
        frequency=frequency, algorithm=algorithm,
        pair_ids=pair_ids, n_pairs_total=n_pairs_total,
        episode_segments=episode_segments,
    )
    return Monitor(env, filename=None)


def make_vec_env(
    X: np.ndarray,
    R: np.ndarray,
    VOL: np.ndarray,
    tickers: list[str],
    lookback: int,
    cfg_env: dict,
    cfg_rl: dict,
    frequency: str = "1m",
    algorithm: str = "PPO",
    pair_ids: np.ndarray | None = None,
    n_pairs_total: int | None = None,
    episode_segments: list | None = None,
    n_envs: int = 1,
) -> VecNormalize | DummyVecEnv:
    """Create a vectorised env, optionally wrapped with VecNormalize.

    ``n_envs > 1`` collects experience from parallel ``SubprocVecEnv`` workers.
    The observation tensors are shared across workers via read-only memmaps
    (see ``_MemmapEnvFactory``) so memory stays flat regardless of ``n_envs``.
    """
    if n_envs and n_envs > 1:
        tmpdir = tempfile.mkdtemp(prefix="rl_shared_")
        atexit.register(shutil.rmtree, tmpdir, ignore_errors=True)
        paths, shapes, dtypes, share_meta = _materialize_shared(
            {"X": X, "R": R, "V": VOL, "P": pair_ids}, tmpdir
        )
        factory = _MemmapEnvFactory(
            paths, shapes, dtypes, share_meta, tickers, lookback, cfg_env,
            frequency, algorithm, n_pairs_total, episode_segments,
        )
        vec = SubprocVecEnv([factory for _ in range(int(n_envs))], start_method="spawn")
    else:
        vec = DummyVecEnv([lambda: make_env(
            X, R, VOL, tickers, lookback, cfg_env, frequency, algorithm,
            pair_ids=pair_ids, n_pairs_total=n_pairs_total,
            episode_segments=episode_segments,
        )])

    if cfg_rl.get("normalize_obs", False) or cfg_rl.get("normalize_reward", False):
        vec = VecNormalize(
            vec,
            norm_obs=cfg_rl.get("normalize_obs", True),
            norm_reward=cfg_rl.get("normalize_reward", True),
            clip_obs=cfg_rl.get("clip_obs", 10.0),
            gamma=cfg_rl.get("gamma", 0.99),
        )
    return vec


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def create_model(
    vec_env,
    cfg_rl: dict,
    cfg_env: dict,
    n_features: int,
    lookback: int,
    n_pairs: int,
    tb_log: str | None = None,
    device: str = "cpu",
):
    """
    Create a model (PPO, SAC, or DQN) with optional CNN feature extractor.

    Parameters
    ----------
    vec_env : VecEnv
        Vectorised training environment.
    cfg_rl : dict
        RL hyperparameters from CONFIG["RL"].
    cfg_env : dict
        Environment config from CONFIG["ENV"] (needed for n_pairs etc.).
    n_features, lookback, n_pairs : int
        Dimensions for the CNN feature extractor.
    """

    # Get the algorithm to train (default to PPO)
    algorithm = cfg_rl.get("algorithm", "PPO").upper()

    # ----- Shared Policy kwargs (feature extractor only) -----
    policy_kwargs = {}

    if cfg_rl.get("feature_extractor", "mlp") == "cnn":
        policy_kwargs["features_extractor_class"] = CNNFeatureExtractor
        policy_kwargs["features_extractor_kwargs"] = dict(
            n_features=n_features,
            lookback=lookback,
            n_pairs=n_pairs,
            features_dim=cfg_rl.get("cnn_features_dim", 128),
        )

    if cfg_rl.get("use_sde", False):
        policy_kwargs["log_std_init"] = -2.0

    # ----- Shared hyperparameters -----
    pi_arch = cfg_rl.get("net_arch_pi", [64, 64])
    vf_arch = cfg_rl.get("net_arch_vf", [64, 64])
    
    # Per-algorithm starting LR: off-policy SAC/DQN are far more sensitive to a
    # high LR than on-policy PPO (a large step on a bootstrapped Q-target is a
    # common cause of value-function divergence), so they default to a lower
    # rate via learning_rate_by_algo. Falls back to the shared "learning_rate".
    lr_start = float(
        (cfg_rl.get("learning_rate_by_algo") or {}).get(
            algorithm, cfg_rl.get("learning_rate", 3e-4))
    )
    learning_rate = LinearSchedule(
        start=lr_start,
        end=min(1e-5, lr_start),
        end_fraction=1.0,
    )
    gamma = cfg_rl.get("gamma", 0.995)

    # Size the off-policy replay buffer to both the training horizon and
    # available RAM (see _safe_replay_buffer_size). This keeps SAC/DQN from
    # OOM-ing regardless of how large "timesteps" is set for a real run.
    timesteps = int(cfg_rl.get("timesteps", 2e6))
    obs_dim = int(np.prod(vec_env.observation_space.shape))
    buffer_size = _safe_replay_buffer_size(
        cfg_rl.get("buffer_size", 1e6), timesteps, obs_dim,
        mem_fraction=cfg_rl.get("buffer_mem_fraction", 0.4),
        mem_bytes=cfg_rl.get("buffer_mem_bytes"),
    )
    if algorithm in ("SAC", "DQN"):
        requested = int(cfg_rl.get("buffer_size", 1e6))
        if buffer_size < min(requested, timesteps):
            print(f"  [buffer] replay buffer capped to {buffer_size:,} transitions "
                  f"(requested={requested:,}, obs_dim={obs_dim}) to fit RAM")

    # ----- Instantiate correct algorithm with its specific hyperparameters -----
    if algorithm == "PPO":
        # PPO uses: dict(pi=[...], vf=[...]) for policy and value function
        policy_kwargs["net_arch"] = dict(pi=pi_arch, vf=vf_arch)
        
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=learning_rate,
            n_steps=cfg_rl.get("n_steps", 2048),
            batch_size=cfg_rl.get("batch_size", 128),
            n_epochs=cfg_rl.get("n_epochs", 10),
            gamma=gamma,
            gae_lambda=cfg_rl.get("gae_lambda", 0.95),
            clip_range=cfg_rl.get("clip_range", 0.2),
            clip_range_vf=cfg_rl.get("clip_range_vf", None),
            ent_coef=cfg_rl.get("ent_coef", 0.05),
            vf_coef=cfg_rl.get("vf_coef", 0.5),
            max_grad_norm=cfg_rl.get("max_grad_norm", 0.5),
            use_sde=cfg_rl.get("use_sde", False),
            sde_sample_freq=cfg_rl.get("sde_sample_freq", -1),
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log,
            device=device,
            verbose=0,
        )
    elif algorithm == "SAC":
        # SAC uses: dict(pi=[...], qf=[...]) for policy and Q-function (critic)
        policy_kwargs["net_arch"] = dict(pi=pi_arch, qf=vf_arch)
        
        model = SAC(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            optimize_memory_usage=False,
            learning_starts=int(cfg_rl.get("learning_starts", 1000)),  # Conservative warmup
            batch_size=cfg_rl.get("batch_size", 128),                  # Smaller than PPO's 128 default
            tau=cfg_rl.get("tau", 0.005),
            gamma=gamma,
            train_freq=cfg_rl.get("train_freq", 4),                    # Update every 4 steps
            gradient_steps=cfg_rl.get("gradient_steps", 2),            # 2 gradient steps per update
            ent_coef=cfg_rl.get("ent_coef_SAC", "auto"),
            # Higher target entropy keeps the squashed-Gaussian policy stochastic
            # so it doesn't collapse to the deterministic "always ~0 / stay flat"
            # action. SB3 default ("auto") = -action_dim = -1 (near-deterministic
            # allowed); a larger value (e.g. 0.0) forces a wider action spread.
            target_entropy=cfg_rl.get("target_entropy_SAC", "auto"),
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log,
            device=device,
            verbose=0,
        )
    elif algorithm == "DQN":
        # DQN uses: [...] as a simple list for the Q-network (no dict)
        policy_kwargs["net_arch"] = vf_arch

        # Target-network sync cadence. Primary knob is a fraction of total
        # timesteps so it scales with the (epochs-based, per-frequency) budget;
        # an explicit target_update_interval overrides with a fixed step count.
        explicit_tui = cfg_rl.get("target_update_interval")
        if explicit_tui:
            target_update = int(explicit_tui)
        else:
            frac = float(cfg_rl.get("target_update_fraction", 0.02))
            target_update = max(1, int(round(int(cfg_rl.get("timesteps", 2e6)) * frac)))

        model = DQN(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=int(cfg_rl.get("learning_starts", 5000)),   # More warmup for discrete learning
            batch_size=cfg_rl.get("batch_size", 32),                     # Smaller batch for stability
            gamma=gamma,
            train_freq=cfg_rl.get("train_freq", 4),                      # Update every 4 steps
            gradient_steps=cfg_rl.get("gradient_steps", 1),              # 1 gradient step per update
            target_update_interval=target_update,
            exploration_fraction=cfg_rl.get("exploration_fraction", 0.1),
            exploration_initial_eps=cfg_rl.get("exploration_initial_eps", 1.0),
            exploration_final_eps=cfg_rl.get("exploration_final_eps", 0.05),
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log,
            device=device,
            verbose=0,
        )
    else:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. Supported: PPO, SAC, DQN. "
            f"Set cfg_rl['algorithm'] to one of these values."
        )

    return model


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def train_single(
    X_train: np.ndarray,
    R_train: np.ndarray,
    VOL_train: np.ndarray,
    X_val: np.ndarray,
    R_val: np.ndarray,
    VOL_val: np.ndarray,
    tickers: list[str],
    lookback: int,
    cfg: dict,
    frequency: str = "1m",
    fee_bps: float | None = None,
    models_dir: str = "./models",
    tag: str = "",
    verbose: bool = True,
    train_pair_ids: np.ndarray | None = None,
    val_pair_ids: np.ndarray | None = None,
    n_pairs_total: int | None = None,
    train_segments: list | None = None,
    val_segments: list | None = None,
    progress_cb=None,
    finalize_cb=None,
) -> str:
    """
    Train a single PPO model and return the save path of the best model.

    If ``fee_bps`` is given, it overrides ``cfg["ENV"]["transaction_costs"]["taker_bps"]``.

    ``train_pair_ids``/``val_pair_ids`` + ``n_pairs_total`` enable the pair-identity
    one-hot; ``train_segments``/``val_segments`` confine each episode to a single
    contiguous (pair, interval) block.
    """
    cfg = deepcopy(cfg)
    if fee_bps is not None:
        cfg["ENV"]["transaction_costs"]["taker_bps"] = fee_bps

    cfg_env = cfg["ENV"]
    cfg_rl = cfg["RL"]

    # Resolve training length from epochs (1 epoch = 1 day of bars), scaled per
    # frequency, before anything downstream reads cfg_rl["timesteps"] (the model
    # factory's replay-buffer sizing and model.learn). Explicit timesteps wins.
    cfg_rl["timesteps"] = _resolve_timesteps(cfg_rl, frequency)

    # Inject RL config into env config so StatArbEnv can access discrete_actions
    cfg_env["RL"] = cfg_rl
    n_features = X_train.shape[2]
    # Pair-identity one-hot width: total distinct pairs when available, else the
    # single degenerate slot (X.shape[1]).
    n_pairs = int(n_pairs_total) if n_pairs_total else X_train.shape[1]
    algorithm = cfg_rl.get("algorithm", "PPO").upper()

    os.makedirs(models_dir, exist_ok=True)

    # Build environments (pass algorithm for action space switching).
    # Training collects from n_envs parallel workers (PPO only); the validation
    # env stays single so evaluation/Sharpe is computed on one deterministic env.
    n_envs = _resolve_n_envs(cfg_rl, algorithm)
    if verbose and n_envs > 1:
        print(f"  Parallel collection: {n_envs} env workers (SubprocVecEnv, memmap-shared)")
    vec_train = make_vec_env(
        X_train, R_train, VOL_train, tickers, lookback, cfg_env, cfg_rl, frequency,
        algorithm=algorithm, pair_ids=train_pair_ids, n_pairs_total=n_pairs_total,
        episode_segments=train_segments, n_envs=n_envs,
    )
    vec_val = make_vec_env(
        X_val, R_val, VOL_val, tickers, lookback, cfg_env, cfg_rl, frequency,
        algorithm=algorithm, pair_ids=val_pair_ids, n_pairs_total=n_pairs_total,
        episode_segments=val_segments, n_envs=1,
    )
    # The validation env must NOT update or apply its own normalization stats:
    # it is synced from the training env before each evaluation (see
    # SharpeEvalCallback) so the policy sees train-consistent observations.
    if isinstance(vec_val, VecNormalize):
        vec_val.training = False
        vec_val.norm_reward = False

    model = create_model(
        vec_train,
        cfg_rl,
        cfg_env,
        n_features=n_features,
        lookback=lookback,
        n_pairs=n_pairs,
        tb_log=cfg.get("IO", {}).get("tb_logdir"),
    )

    ann_factor = ANNUALIZATION.get(frequency, 365 * 24 * 60)

    # Validation cadence: evaluate ~n_evals times across the (frequency-scaled)
    # run, so the interval tracks the epochs-based budget instead of a fixed
    # step count. An explicit EVAL["frequency"] overrides.
    eval_cfg = cfg.get("EVAL", {})
    n_evals = int(eval_cfg.get("n_evals", 20) or 20)
    eval_every = int(eval_cfg.get("frequency") or max(1, cfg_rl["timesteps"] // max(1, n_evals)))
    patience = _resolve_patience(eval_cfg.get("early_stopping_patience", 5), frequency)
    if verbose:
        print(f"  Validation every {eval_every:,} steps (~{n_evals} evals); "
              f"early_stopping={eval_cfg.get('early_stopping', True)} "
              f"patience={patience} (freq={frequency})")

    # Callbacks
    sharpe_cb = SharpeEvalCallback(
        eval_env=vec_val,
        eval_freq=eval_every,
        n_eval_episodes=eval_cfg.get("n_eval_episodes", 3),
        best_model_save_path=models_dir,
        ann_factor=ann_factor,
        log_path=models_dir,
        verbose=1 if verbose else 0,
        early_stopping=eval_cfg.get("early_stopping", True),
        patience=patience,
        min_delta=eval_cfg.get("early_stopping_min_delta", 0.0),
        selection_metric=eval_cfg.get("val_selection_metric", "sharpe"),
    )

    action_cb = ActionStatsCallback(
        eval_env=vec_val,
        eval_freq=eval_every,
        n_eval_episodes=1,
    )

    callbacks = [sharpe_cb, action_cb]

    # Optionally stop training when the policy collapses to a degenerate action
    # (std≈0 or saturated to ±1). Off by default: we'd rather let every model
    # train the full step budget and judge it on final/validation metrics than
    # cut runs short — ActionStatsCallback still LOGS collapse warnings either
    # way. Set EVAL["stop_on_collapse"]=True to re-enable the early halt.
    if eval_cfg.get("stop_on_collapse", False):
        collapse_cb = PolicyCollapseCallback(
            eval_env=vec_val,
            check_freq=eval_every,
            action_std_threshold=eval_cfg.get("action_std_threshold", 0.01),
            action_extreme_threshold=eval_cfg.get("action_extreme_threshold", 0.99),
        )
        callbacks.append(collapse_cb)

    # Anneal PPO entropy coefficient start -> final over training (PPO only;
    # SAC uses auto entropy tuning, DQN has none). No-op when final == start.
    if algorithm == "PPO":
        ent_start = float(cfg_rl.get("ent_coef", 0.05))
        ent_final = float(cfg_rl.get("ent_coef_final", ent_start))
        if ent_final != ent_start:
            callbacks.append(EntropyAnnealCallback(ent_start, ent_final))
            if verbose:
                print(f"  Entropy coef annealed {ent_start} -> {ent_final} over training")

    # Stream timestep progress to an external reporter (the parallel grid's live
    # status view). Independent of `verbose`, which workers turn off.
    if progress_cb is not None:
        callbacks.append(_StepProgressCallback(total=int(cfg_rl["timesteps"]), cb=progress_cb))

    callback = CallbackList(callbacks)

    timesteps = int(cfg_rl.get("timesteps", 2e6))

    label = tag or f"freq{frequency}_fee{fee_bps}"
    if verbose:
        print(f"\n{'='*60}")
        print(f"TRAINING: {label}")
        print(f"  frequency={frequency}  fee={fee_bps} bps  timesteps={timesteps:,}")
        print(f"  reward={cfg_env['reward']['type']}  extractor={cfg_rl.get('feature_extractor','mlp')}")
        print(f"{'='*60}")

    try:
        # Rich progress bars can recurse/crash in some notebook renderers.
        model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)
    except KeyboardInterrupt:
        # Don't discard the work done since the last periodic eval: run one
        # final validation Sharpe sweep on the current policy, log it, and
        # refresh the best checkpoint if it improved. The _final.zip below still
        # saves the interrupted weights regardless. Eval failures must not mask
        # the interrupt, so they're swallowed with a note.
        sys.stdout.write(
            f"\n⚠️  Interrupted: {label} @ {model.num_timesteps:,} steps — "
            f"running final validation eval…\n"
        )
        sys.stdout.flush()
        try:
            rec = sharpe_cb.evaluate_and_log(interrupted=True)
            sys.stdout.write(
                f"  Final eval: Sharpe={rec['sharpe_mean']:+.4f}  "
                f"FinalV={rec['final_value_mean']:.4f}  (best={sharpe_cb.best_sharpe:+.4f})\n"
            )
        except Exception as e:
            sys.stdout.write(f"  Final eval skipped ({type(e).__name__}: {e})\n")
        sys.stdout.flush()
    finally:
        gc.collect()

    # Env steps are done; signal the orchestrator we're now in the post-training
    # tail (save + final validation eval) so its status panel can show a distinct
    # "finalizing" state instead of a stuck-looking "running 100%".
    if finalize_cb is not None:
        try:
            finalize_cb()
        except Exception:
            pass

    # Save final model
    final_path = os.path.join(models_dir, f"{label}_final.zip")
    model.save(final_path)

    # Also save VecNormalize stats if used
    if isinstance(vec_train, VecNormalize):
        norm_path = os.path.join(models_dir, f"{label}_vecnorm.pkl")
        vec_train.save(norm_path)

    # Persist a model card so evaluation can organize plots by the reward type
    # and beta variant this model was trained with (these are global per run and
    # not otherwise recoverable from the saved policy). beta_variant_names maps
    # the beta_adjusted bool -> a folder-friendly name (e.g. True->"beta").
    beta_adjusted = bool(cfg_env.get("beta_adjusted_portfolio", False))
    beta_name = _beta_name(cfg)
    model_card = {
        "algorithm": algorithm,
        "frequency": frequency,
        "fee_bps": fee_bps,
        "reward_type": (cfg_env.get("reward", {}) or {}).get("type"),
        "beta_adjusted": beta_adjusted,
        "beta_name": beta_name,
        "lookback": lookback,
        "timesteps": int(cfg_rl.get("timesteps", 0)) or None,
        "tag": label,
    }
    try:
        with open(os.path.join(models_dir, "model_card.json"), "w") as _f:
            json.dump(model_card, _f, indent=2)
    except OSError:
        pass

    # Persist a compact run summary so the live grid view (and any post-hoc
    # inspection) can show how far training actually got — full run vs early
    # stop vs interrupt — plus the best-eval stats. Best-effort; never fatal.
    try:
        trained = int(getattr(model, "num_timesteps", timesteps) or timesteps)
        bsh = float(getattr(sharpe_cb, "best_sharpe", float("-inf")))
        interrupted = (not getattr(sharpe_cb, "stopped_early", False)
                       and trained < int(0.99 * timesteps))
        run_summary = {
            "total_timesteps": int(timesteps),
            "trained_timesteps": trained,
            "completed_frac": (trained / timesteps) if timesteps else 1.0,
            "stopped_early": bool(getattr(sharpe_cb, "stopped_early", False)),
            "interrupted": bool(interrupted),
            "best_sharpe": bsh if bsh > -1e30 else None,
            "best_step": int(getattr(sharpe_cb, "best_step", 0) or 0),
            "best_final_value": getattr(sharpe_cb, "best_final_value", None),
            "n_evals": len(getattr(sharpe_cb, "eval_history", []) or []),
        }
        with open(os.path.join(models_dir, "run_summary.json"), "w") as _f:
            json.dump(run_summary, _f, indent=2)
    except Exception:
        pass

    best_path = os.path.join(models_dir, "best_model.zip")
    if os.path.exists(best_path):
        if verbose:
            sel = (cfg.get("EVAL", {}) or {}).get("val_selection_metric", "sharpe")
            score = getattr(sharpe_cb, "best_score", getattr(sharpe_cb, "best_sharpe", float("nan")))
            print(f"Best model ({sel}): {best_path}  ({sel}={score:.4f})")
    if verbose:
        print(f"Final model: {final_path}")

    del model
    gc.collect()
    return best_path if os.path.exists(best_path) else final_path


# ---------------------------------------------------------------------------
# Multi-fee sweep
# ---------------------------------------------------------------------------

def train_multi_fee(
    fee_structures: list[float],
    X_train: np.ndarray,
    R_train: np.ndarray,
    VOL_train: np.ndarray,
    X_val: np.ndarray,
    R_val: np.ndarray,
    VOL_val: np.ndarray,
    tickers: list[str],
    lookback: int,
    cfg: dict,
    frequency: str = "1m",
    models_dir: str = "./models",
    verbose: bool = True,
    train_pair_ids: np.ndarray | None = None,
    val_pair_ids: np.ndarray | None = None,
    n_pairs_total: int | None = None,
    train_segments: list | None = None,
    val_segments: list | None = None,
) -> dict[float, str]:
    """Train one model per fee level. Returns {fee_bps: model_path}."""
    results = {}
    if verbose:
        print(f"\n{'='*70}")
        print(f"MULTI-FEE TRAINING  |  freq={frequency}  |  fees={fee_structures}")
        print(f"{'='*70}")

    for fee in fee_structures:
        tag = f"freq{frequency}_fee{fee}bps"
        sub_dir = os.path.join(models_dir, tag)
        path = train_single(
            X_train, R_train, VOL_train,
            X_val, R_val, VOL_val,
            tickers, lookback, cfg,
            frequency=frequency,
            fee_bps=fee,
            models_dir=sub_dir,
            tag=tag,
            verbose=verbose,
            train_pair_ids=train_pair_ids,
            val_pair_ids=val_pair_ids,
            n_pairs_total=n_pairs_total,
            train_segments=train_segments,
            val_segments=val_segments,
        )
        results[fee] = path

    if verbose:
        print(f"\n{'='*70}")
        print("MULTI-FEE COMPLETE")
        for fee, p in results.items():
            print(f"  {fee:6.2f} bps → {p}")
        print(f"{'='*70}")
    return results


# ---------------------------------------------------------------------------
# Multi-frequency sweep
# ---------------------------------------------------------------------------

def train_multi_frequency(
    frequencies: list[str],
    fee_structures: list[float],
    data_by_freq: dict,  # freq → (X_train, R_train, VOL_train, X_val, R_val, VOL_val)
    tickers: list[str],
    lookback: int,
    cfg: dict,
    models_dir: str = "./models",
    verbose: bool = True,
) -> dict[str, dict[float, str]]:
    """
    Train models for every (frequency, fee) combination.

    Parameters
    ----------
    frequencies : list[str]
        e.g. ["1m", "5m", "30m"]
    fee_structures : list[float]
        e.g. [0.0, 1.7, 5.0]
    data_by_freq : dict
        Mapping from frequency string to a tuple of
        (X_train, R_train, VOL_train, X_val, R_val, VOL_val).
    """
    all_results: dict[str, dict[float, str]] = {}

    if verbose:
        total = len(frequencies) * len(fee_structures)
        print(f"\n{'='*70}")
        print("MULTI-FREQUENCY x MULTI-FEE TRAINING")
        print(f"  Frequencies: {frequencies}")
        print(f"  Fee structures: {fee_structures}")
        print(f"  Total models: {total}")
        print(f"{'='*70}")

    for freq in frequencies:
        if freq not in data_by_freq:
            print(f"⚠️  No data for frequency {freq}, skipping.")
            continue

        X_tr, R_tr, V_tr, X_va, R_va, V_va = data_by_freq[freq]
        freq_dir = os.path.join(models_dir, f"freq_{freq}")

        results = train_multi_fee(
            fee_structures=fee_structures,
            X_train=X_tr,
            R_train=R_tr,
            VOL_train=V_tr,
            X_val=X_va,
            R_val=R_va,
            VOL_val=V_va,
            tickers=tickers,
            lookback=lookback,
            cfg=cfg,
            frequency=freq,
            models_dir=freq_dir,
            verbose=verbose,
        )
        all_results[freq] = results

    if verbose:
        print(f"\n{'='*70}")
        print("ALL TRAINING COMPLETE")
        for freq, fee_dict in all_results.items():
            for fee, path in fee_dict.items():
                print(f"  [{freq}] {fee:.2f} bps → {path}")
        print(f"{'='*70}")

    return all_results


# ---------------------------------------------------------------------------
# Parallel grid (algorithm × frequency × fee) across processes
# ---------------------------------------------------------------------------

# Package root (…/rl_training) so spawned workers can import src.training.train.
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _shared_nbytes(shared_entry) -> int:
    """Total bytes of one frequency's materialized tensors.

    ``shared_entry`` is the ``(paths, shapes, dtypes, meta)`` tuple returned by
    ``_materialize_shared``. Used to reserve page-cache headroom when deciding
    concurrency, so a worker's mmap working set is not forced into swap.
    """
    _, shapes, dtypes, _meta = shared_entry
    total = 0
    for key, shp in shapes.items():
        n = 1
        for d in shp:
            n *= int(d)
        total += n * np.dtype(dtypes[key]).itemsize
    return total


def _beta_name(cfg: dict) -> str:
    """Folder-friendly beta-variant name ("standard"/"beta") from the config.

    Mirrors the model-card logic so the on-disk model tree matches the reports
    plot tree (`<beta>/<reward>/<algo>/<freq>/...`).
    """
    ba = bool((cfg.get("ENV", {}) or {}).get("beta_adjusted_portfolio", False))
    names = (cfg.get("EVAL", {}) or {}).get("beta_variant_names", {True: "beta", False: "standard"})
    return names.get(ba, names.get(str(ba), "beta" if ba else "standard"))


def _resolve_max_parallel(spec, n_tasks: int, reserve_bytes: int = 0,
                          gb_per_run: float = 2.0,
                          ram_protection_guard: bool = False) -> int:
    """Number of training runs to execute concurrently.

    ``"auto"`` uses ~half the cores, bounded by free RAM. ``reserve_bytes`` is
    held back before dividing the rest per run — it covers the page-cache
    working set of the largest shared tensor so concurrent mmaps don't thrash
    into swap. ``gb_per_run`` is the per-worker non-reclaimable footprint
    (interpreter + torch + model + replay-buffer share). Never exceeds the task
    count.

    ``ram_protection_guard`` pins concurrency STRICTLY to half the cores: it
    bypasses both an explicit ``spec`` and the free-RAM reduction below, giving
    deterministic, conservative scheduling (and avoiding the case where ``"auto"``
    collapses to 1 under transient memory pressure). Still bounded by ``n_tasks``.
    """
    cpu = os.cpu_count() or 4
    half = max(1, cpu // 2)
    if ram_protection_guard:
        return max(1, min(half, n_tasks))
    if isinstance(spec, int) and spec > 0:
        return max(1, min(spec, n_tasks))
    k = half
    try:
        import psutil
        avail = psutil.virtual_memory().available
        usable = max(1.0 * 1024**3, avail - int(reserve_bytes))
        k = min(k, max(1, int(usable // (gb_per_run * 1024**3))))
    except Exception:
        pass
    return max(1, min(k, n_tasks))


class _StepProgressCallback(BaseCallback):
    """Stream training progress to ``cb(num_timesteps, total)`` ~100x per run.

    Used by the parallel grid so each worker can report its timestep count back
    to the orchestrator's live status view. ``cb`` must be cheap and exception
    tolerant — failures here never interrupt training.
    """

    def __init__(self, total: int, cb):
        super().__init__(0)
        self.total = max(1, int(total))
        self.cb = cb
        self.every = max(1, self.total // 100)
        self._last = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.every:
            self._last = self.num_timesteps
            try:
                self.cb(self.num_timesteps, self.total)
            except Exception:
                pass
        return True

    def _on_training_end(self) -> None:
        try:
            self.cb(self.total, self.total)
        except Exception:
            pass


class _GridProgressView:
    """Live status panel for ``train_grid_parallel``.

    Tracks every (algo, freq, fee) cell as pending → running → done/failed and
    renders a refreshing panel: an overall progress bar plus a per-cell line with
    a mini timestep bar for in-flight runs. In a Jupyter kernel it updates one
    display in place; otherwise it throttles to a periodic text dump. The
    orchestrator drives it from (a) worker status events drained off a queue and
    (b) future completions.
    """

    _SYM = {"pending": "⏳", "running": "▶", "finalizing": "⚙",
            "done": "✓", "failed": "✗"}

    def __init__(self, tasks, max_parallel, enabled=True, mode="train"):
        self.enabled = bool(enabled)
        self.max_parallel = int(max_parallel)
        # "train" reads run_summary.json to report early-stop vs full-run; "eval"
        # shows test-set metrics (return / max drawdown) set by the orchestrator.
        self.mode = mode
        self.rows = [
            {"idx": t["idx"], "algo": t["algo"], "freq": t["freq"], "fee": t["fee"],
             "dir": t["models_dir"], "status": "pending", "step": 0, "total": 0,
             "t0": None, "tf": None, "t1": None, "sharpe": None, "err": None,
             "summary": None, "metrics": None}
            for t in tasks
        ]
        self.by_idx = {r["idx"]: r for r in self.rows}
        self._start = None
        self._last_fallback = 0.0
        self._disp_id = "grid_progress_view"
        self._ipy = self._detect_ipython()

    @staticmethod
    def _detect_ipython():
        try:
            from IPython import get_ipython
            if get_ipython() is None:
                return None
            from IPython.display import display, update_display, HTML
            return (display, update_display, HTML)
        except Exception:
            return None

    # ---- lifecycle (called by the orchestrator) ----
    def start(self):
        if not self.enabled:
            return
        import time
        self._start = time.monotonic()
        if self._ipy:
            display, _update, HTML = self._ipy
            display(HTML(self._html()), display_id=self._disp_id)
        else:
            print(self._text())

    def on_event(self, ev):
        r = self.by_idx.get(ev.get("idx"))
        if r is None:
            return
        import time
        kind = ev.get("event")
        if kind == "start":
            r["status"] = "running"
            r["t0"] = r["t0"] or time.monotonic()
            r["total"] = int(ev.get("total") or r["total"])
        elif kind == "progress":
            r["status"] = "running"
            r["t0"] = r["t0"] or time.monotonic()
            r["step"] = int(ev.get("step") or r["step"])
            if ev.get("total"):
                r["total"] = int(ev["total"])
        elif kind == "finalizing":
            # Env steps are done; the worker is now saving the model + running
            # its final validation eval before the future resolves to "done".
            r["status"] = "finalizing"
            r["t0"] = r["t0"] or time.monotonic()
            r["tf"] = time.monotonic()
            r["step"] = r["total"] or r["step"]

    def on_done(self, idx, ok, error=None):
        r = self.by_idx.get(idx)
        if r is None:
            return
        import time
        r["t1"] = time.monotonic()
        if ok:
            r["status"] = "done"
            r["step"] = r["total"] or r["step"]
            if self.mode == "train":
                summ = self._read_run_summary(r["dir"])
                r["summary"] = summ
                r["sharpe"] = (summ or {}).get("best_sharpe")
                if r["sharpe"] is None:
                    r["sharpe"] = self._read_best_sharpe(r["dir"])
            # eval mode: the orchestrator fills in sharpe + test metrics after this
        else:
            r["status"] = "failed"
            r["err"] = (error or "error")[:48]

    def render(self, final=False):
        if not self.enabled:
            return
        if self._ipy:
            _display, update_display, HTML = self._ipy
            update_display(HTML(self._html()), display_id=self._disp_id)
        else:
            import time
            now = time.monotonic()
            if final or now - self._last_fallback >= 5:
                self._last_fallback = now
                print(self._text())

    # ---- rendering helpers ----
    @staticmethod
    def _bar(n, d, w):
        d = max(1, d)
        filled = int(w * min(1.0, n / d))
        return "█" * filled + "░" * (w - filled)

    @staticmethod
    def _fmt(s):
        s = int(max(0, s))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"

    @staticmethod
    def _k(n):
        n = int(n)
        if n >= 1_000_000:
            return f"{n / 1e6:.1f}M"
        if n >= 1_000:
            return f"{n // 1000}k"
        return str(n)

    @staticmethod
    def _read_best_sharpe(d):
        import os
        import json
        try:
            best = None
            with open(os.path.join(d, "val_eval.jsonl")) as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    v = json.loads(ln).get("sharpe_mean")
                    if v is not None and (best is None or v > best):
                        best = float(v)
            return best
        except Exception:
            return None

    @staticmethod
    def _read_run_summary(d):
        import os
        import json
        try:
            with open(os.path.join(d, "run_summary.json")) as f:
                return json.load(f)
        except Exception:
            return None

    @staticmethod
    def _pct(x):
        return f"{(float(x) - 1.0) * 100:+.1f}%"

    def _counts(self):
        c = {"pending": 0, "running": 0, "finalizing": 0, "done": 0, "failed": 0}
        for r in self.rows:
            c[r["status"]] += 1
        return c

    def _row_text(self, r, now):
        sym = self._SYM[r["status"]]
        head = (f"  {sym} {r['algo']:<4} {r['freq']:<4} "
                f"{str(r['fee']) + 'bps':<8} {r['status']:<8}")
        if r["status"] == "running":
            st, tot = r["step"], max(1, r["total"])
            el = self._fmt(now - r["t0"]) if r["t0"] else "0:00"
            detail = (f"[{self._bar(st, tot, 12)}] "
                      f"{self._k(st)}/{self._k(tot)} {int(100 * min(1.0, st / tot)):>3}%  {el}")
        elif r["status"] == "finalizing":
            tot = max(1, r["total"])
            # Freeze the elapsed clock at the moment training steps finished
            # (t0 -> tf); the finalizing tail itself doesn't keep ticking.
            el = self._fmt((r["tf"] or now) - r["t0"]) if r["t0"] else "0:00"
            detail = (f"[{self._bar(tot, tot, 12)}] "
                      f"{self._k(tot)}/{self._k(tot)} 100%  {el}  "
                      f"saving + final evaluation")
        elif r["status"] == "done":
            dur = self._fmt((r["t1"] or now) - r["t0"]) if r["t0"] else "—"
            body = self._done_eval(r) if self.mode == "eval" else self._done_train(r)
            detail = f"{dur:>6}   {body}"
        elif r["status"] == "failed":
            detail = r["err"] or "error"
        else:
            detail = ""
        return head + " " + detail

    def _done_train(self, r):
        """Done-line body for a training run: best Sharpe, the return its best
        checkpoint achieved on validation, and how far training actually ran
        (full run vs early stop vs interrupt, with the best-checkpoint step)."""
        sh = r["sharpe"]
        parts = [f"Sharpe {sh:+6.2f}" if sh is not None else f"{'Sharpe   n/a':<13}"]
        s = r.get("summary") or {}
        fv = s.get("best_final_value")
        parts.append(f"ret {self._pct(fv):>7}" if fv is not None else f"{'ret    n/a':<11}")

        total = int(s.get("total_timesteps") or r.get("total") or 0)
        trained = int(s.get("trained_timesteps") or 0)
        if total > 0 and trained > 0:
            pct = int(round(100 * min(1.0, trained / total)))
            if s.get("stopped_early"):
                tag = "early-stop"
            elif s.get("interrupted"):
                tag = "interrupted"
            else:
                tag = "full-run"
            prog = f"{self._k(trained)}/{self._k(total)} ({pct:>3}%) {tag}"
            best_step = s.get("best_step")
            if best_step:
                prog += f" · best @ {self._k(best_step)}"
            parts.append(prog)
        return "   ".join(parts)

    def _done_eval(self, r):
        """Done-line body for a backtest: test Sharpe, total return, max drawdown.
        Metrics are populated on the row by the eval orchestrator after on_done."""
        sh = r["sharpe"]
        parts = [f"Sharpe {sh:+6.2f}" if sh is not None else f"{'Sharpe   n/a':<13}"]
        m = r.get("metrics") or {}
        fv = m.get("FinalValue")
        if fv is not None:
            parts.append(f"ret {self._pct(fv):>7}")
        dd = m.get("MaxDrawdown")
        if dd is not None:
            parts.append(f"maxDD {float(dd) * 100:+5.1f}%")
        return "   ".join(parts)

    def _text(self):
        import time
        now = time.monotonic()
        el = now - self._start if self._start else 0
        c = self._counts()
        total = len(self.rows)
        finished = c["done"] + c["failed"]
        lines = [
            (f"Training grid · {total} models    "
             f"✓ {c['done']} done    ▶ {c['running']} running    "
             f"⚙ {c['finalizing']} finalizing    "
             f"⏳ {c['pending']} pending    ✗ {c['failed']} failed"),
            (f"[{self._bar(finished, total, 36)}] {finished}/{total}  "
             f"{int(100 * finished / max(1, total))}%    "
             f"{self.max_parallel} concurrent · elapsed {self._fmt(el)}"),
            "",
        ]
        lines += [self._row_text(r, now) for r in self.rows]
        return "\n".join(lines)

    def _html(self):
        import html
        return ("<pre style='line-height:1.25;font-size:12px;margin:0'>"
                f"{html.escape(self._text())}</pre>")


def _grid_worker(task: dict):
    """
    Run one (algorithm, frequency, fee) job in its own process.

    Opens the per-frequency tensors as read-only memmaps — written once by the
    orchestrator and shared across all workers via the OS page cache — and runs
    a single-env training (``n_envs=1``) so concurrent runs don't oversubscribe
    cores. Returns ``(algo, freq, fee, best_model_path)``.
    """
    import numpy as _np
    try:
        import torch
        torch.set_num_threads(max(1, int(task.get("threads_per_worker", 1))))
    except Exception:
        pass

    sh, dt, pa, mt = task["shapes"], task["dtypes"], task["paths"], task.get("meta", {})

    def _open(key):
        return _open_shared(key, pa, sh, dt, mt)

    cfg = deepcopy(task["cfg"])
    cfg["RL"]["algorithm"] = task["algo"]
    cfg["RL"]["n_envs"] = 1                                    # grid is the parallelism
    cfg["RL"]["buffer_mem_bytes"] = task["buffer_mem_bytes"]   # absolute, set once by parent
    # Reward function for this run (grid dimension). Recorded in the model_card by
    # train_single, so eval can read it back.
    if task.get("reward"):
        cfg["ENV"]["reward"]["type"] = task["reward"]
    # Training-length sweep: override the absolute step budget for this run when
    # the grid supplied one (None => keep the config's timesteps/epochs budget).
    if task.get("timesteps") is not None:
        cfg["RL"]["timesteps"] = int(task["timesteps"])

    # Report start + timestep progress to the orchestrator's live status view.
    # Best-effort: a broken/closed queue must never derail training.
    status_q = task.get("status_q")
    idx = task.get("idx")
    total_steps = _resolve_timesteps(cfg["RL"], task["freq"])

    def _emit(ev):
        if status_q is not None:
            try:
                status_q.put_nowait(ev)
            except Exception:
                pass

    _emit({"idx": idx, "event": "start", "total": int(total_steps)})

    def _progress(step, total):
        _emit({"idx": idx, "event": "progress", "step": int(step), "total": int(total)})

    def _finalize():
        _emit({"idx": idx, "event": "finalizing"})

    path = train_single(
        _open("X_tr"), _open("R_tr"), _open("V_tr"),
        _open("X_va"), _open("R_va"), _open("V_va"),
        tickers=task["tickers"], lookback=task["lookback"], cfg=cfg,
        frequency=task["freq"], fee_bps=task["fee"],
        models_dir=task["models_dir"], tag=task["tag"], verbose=False,
        train_pair_ids=_open("P_tr"), val_pair_ids=_open("P_va"),
        n_pairs_total=task["n_pairs_total"],
        train_segments=task["train_segments"], val_segments=task["val_segments"],
        progress_cb=_progress,
        finalize_cb=_finalize,
    )
    return task["algo"], task["freq"], task["reward"], task["fee"], path


def train_grid_parallel(
    algorithms: list[str],
    frequencies: list[str],
    fee_structures: list[float],
    data_by_freq: dict,
    segments_by_freq: dict,
    pair_ids_by_freq: dict,
    tickers: list[str],
    lookback_by_freq: dict,
    cfg: dict,
    n_pairs_total: int = 1,
    models_dir: str = "./models",
    max_parallel="auto",
    verbose: bool = True,
    reward_functions: list[str] | None = None,
    ram_protection_guard: bool = False,
    timesteps_grid: list[int] | None = None,
) -> dict:
    """
    Train the full (algorithm × frequency × fee) grid as parallel processes.

    Per-frequency tensors (train + val + pair ids) are written once to memmap
    files and shared across every worker via the OS page cache, so total memory
    is roughly ``orchestrator data + max_parallel × (interpreter + replay
    buffer)`` regardless of grid size. Each concurrent run is single-env and
    its replay buffer is capped to ``0.4 / max_parallel`` of free RAM so K
    concurrent SAC buffers cannot collectively OOM.

    Returns the nested ``{algo: {freq: {fee: best_model_path}}}`` dict expected
    by the evaluation cell.
    """
    import concurrent.futures as cf
    import multiprocessing as mp
    import queue

    # 0. Self-heal: clear leftover memmap dirs from previously crashed runs
    #    (atexit cleanup does not fire on SIGKILL/OOM/hard crash) so a prior
    #    failure does not silently fill the disk for this one.
    _sweep_stale_tmpdirs(verbose=verbose)

    # 1. Materialize shared, read-only-able memmaps once per frequency.
    tmpdir = tempfile.mkdtemp(prefix="rl_grid_")
    atexit.register(shutil.rmtree, tmpdir, ignore_errors=True)
    try:
        shared = {}
        for freq in frequencies:
            if freq not in data_by_freq:
                continue
            X_tr, R_tr, V_tr, X_va, R_va, V_va = data_by_freq[freq]
            d = os.path.join(tmpdir, freq)
            os.makedirs(d, exist_ok=True)
            shared[freq] = _materialize_shared(
                {
                    "X_tr": X_tr, "R_tr": R_tr, "V_tr": V_tr,
                    "X_va": X_va, "R_va": R_va, "V_va": V_va,
                    "P_tr": pair_ids_by_freq.get(freq, {}).get("train"),
                    "P_va": pair_ids_by_freq.get(freq, {}).get("val"),
                },
                d,
            )

        # Reward functions are a grid dimension (like algorithm/freq/fee). Default
        # to the single configured reward when no explicit list is given.
        if not reward_functions:
            reward_functions = [cfg["ENV"]["reward"].get("type", "sharpe")]
        # Training length is an optional grid dimension. None => one run per cell
        # using the config's timesteps/epochs resolution (no _ts suffix); a list
        # (e.g. [30000, 75000, 150000]) trains each length as a separate model.
        ts_grid = list(timesteps_grid) if timesteps_grid else [None]
        # Beta variant is global per run (single config bool) -> top tree level.
        beta_name = _beta_name(cfg)

        # 2. Build the task list.
        tasks = []
        for algo in algorithms:
            for freq in frequencies:
                if freq not in shared:
                    continue
                lb = int(lookback_by_freq.get(freq, cfg["ENV"]["lookback_window"]))
                paths, shapes, dtypes, share_meta = shared[freq]
                for reward in reward_functions:
                    for fee in fee_structures:
                        for ts in ts_grid:
                            # Mirror the reports plot tree:
                            #   models/<beta>/<reward>/<algo>/<freq>/fee<fee>bps[_ts<N>]/
                            # ts is the optional training-length sweep leaf (None =>
                            # use the config's timesteps/epochs resolution, no suffix).
                            # Including <beta> means standard and beta-adjusted runs
                            # don't overwrite each other.
                            tag = f"fee{fee}bps" if ts is None else f"fee{fee}bps_ts{int(ts)}"
                            leaf = os.path.join(
                                models_dir, beta_name, reward, algo, freq, tag)
                            tasks.append({
                                "idx": len(tasks),  # stable id for the live status view
                                "algo": algo, "freq": freq, "fee": fee, "reward": reward,
                                "timesteps": ts,    # None => config resolution
                                "paths": paths, "shapes": shapes, "dtypes": dtypes,
                                "meta": share_meta,
                                "tickers": tickers, "lookback": lb, "cfg": cfg,
                                "models_dir": leaf,
                                "tag": tag, "n_pairs_total": n_pairs_total,
                                "train_segments": segments_by_freq[freq]["train"],
                                "val_segments": segments_by_freq[freq]["val"],
                            })

        if not tasks:
            print("⚠️  No tasks to run (no data for any requested frequency).")
            return {a: {} for a in algorithms}

        # 3. Resolve concurrency and per-run resource shares.
        #
        # Memory model: each worker mmaps its frequency's tensors (elastic page
        # cache) plus a fixed interpreter+torch+model+replay-buffer working set.
        # Reserve the largest single-frequency tensor so at least one mmap working
        # set stays cached without thrashing, then size every worker's replay
        # buffer from ONE parent-side RAM measurement divided evenly — so workers
        # spawning together can't each grab a fraction of the full free RAM and
        # collectively over-commit (which manifests as swap thrash / "stuck").
        max_freq_bytes = max((_shared_nbytes(s) for s in shared.values()), default=0)
        try:
            import psutil
            avail_bytes = psutil.virtual_memory().available
        except Exception:
            avail_bytes = 8 * 1024**3
        # Replay-buffer RAM is a single fixed pool (30% of free RAM after the
        # page-cache reserve), shared evenly across workers — so reserve it once
        # here and let _resolve_max_parallel divide only the *fixed* per-worker
        # footprint (interpreter+torch+model). Reserving both the largest tensor
        # and the buffer pool avoids double-counting the buffer in gb_per_run.
        buffer_budget_total = int(0.3 * max(avail_bytes - max_freq_bytes, 1024**3))
        max_parallel = _resolve_max_parallel(
            max_parallel, len(tasks),
            reserve_bytes=max_freq_bytes + buffer_budget_total,
            gb_per_run=1.2,
            ram_protection_guard=ram_protection_guard,
        )
        threads_per_worker = max(1, (os.cpu_count() or 4) // max_parallel)
        buffer_mem_bytes = max(64 * 1024**2, buffer_budget_total // max_parallel)
        for t in tasks:
            t["threads_per_worker"] = threads_per_worker
            t["buffer_mem_bytes"] = buffer_mem_bytes

        if verbose:
            print(f"\n{'='*70}")
            print("PARALLEL GRID TRAINING")
            print(f"  Tasks: {len(tasks)}  |  concurrent runs: {max_parallel}  "
                  f"|  threads/run: {threads_per_worker}")
            print(f"  Page-cache reserved for largest freq tensor: {max_freq_bytes/1e9:.1f} GB")
            print(f"  Per-run replay-buffer RAM budget: {buffer_mem_bytes/1e9:.2f} GB "
                  f"({max_parallel} × = {buffer_mem_bytes*max_parallel/1e9:.1f} GB total)")
            print(f"{'='*70}")

        # Ensure spawned children can import this module regardless of how the
        # parent set up sys.path (spawn reads PYTHONPATH at interpreter startup).
        os.environ["PYTHONPATH"] = _PKG_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

        # 4. Run with a live status view (pending → running → done/failed).
        #
        # Workers stream start/progress events over a Manager queue; the parent
        # interleaves draining that queue with reaping finished futures so the
        # panel updates ~twice a second while long runs are still in flight
        # (cf.as_completed alone would block and only surface completions).
        results: dict = {a: {} for a in algorithms}
        manager = mp.Manager()
        status_q = manager.Queue()
        for t in tasks:
            t["status_q"] = status_q
        view = _GridProgressView(tasks, max_parallel, enabled=verbose)
        view.start()
        ctx = mp.get_context("spawn")
        try:
            with cf.ProcessPoolExecutor(max_workers=max_parallel, mp_context=ctx) as ex:
                futures = {ex.submit(_grid_worker, t): t for t in tasks}
                pending = set(futures)
                while pending:
                    # Drain worker status events (start / progress).
                    while True:
                        try:
                            view.on_event(status_q.get_nowait())
                        except queue.Empty:
                            break
                    # Reap finished runs without blocking the event drain.
                    finished, pending = cf.wait(
                        pending, timeout=0.5, return_when=cf.FIRST_COMPLETED
                    )
                    for fut in finished:
                        t = futures[fut]
                        try:
                            algo, freq, reward, fee, path = fut.result()
                            # Inner key encodes reward+fee for the in-session summary;
                            # eval discovers models by walking the tree + model cards.
                            results.setdefault(algo, {}).setdefault(freq, {})[
                                f"{reward}_fee{fee}bps"] = path
                            view.on_done(t["idx"], ok=True)
                        except Exception as e:
                            view.on_done(t["idx"], ok=False, error=str(e))
                    view.render()
                # Final drain so the panel ends in its terminal state.
                while True:
                    try:
                        view.on_event(status_q.get_nowait())
                    except queue.Empty:
                        break
                view.render(final=True)
        finally:
            manager.shutdown()

        if verbose:
            print(f"\n{'='*70}")
            print("PARALLEL GRID COMPLETE")
            print(f"{'='*70}")
        return results
    finally:
        # Always remove the scratch memmaps, even on crash. atexit alone
        # leaks them in a long-lived Jupyter kernel (the process never exits).
        shutil.rmtree(tmpdir, ignore_errors=True)
        # Reclaim RAM (torch cache + GC) and sweep any worker leftovers so the
        # kernel isn't left holding multi-GB after the grid completes.
        release_training_memory(verbose=verbose)
