"""parallel_eval.py — Run model backtests concurrently across processes.

Mirrors ``training.train.train_grid_parallel``: each frequency's TEST tensors are
written once to shared read-only memmaps and every worker maps them, so memory
stays flat regardless of how many models run at once. Each worker loads one
model, backtests it over its (subsampled) segments, and returns the equity curve
+ metrics. This collapses the otherwise-sequential per-model eval onto all cores.

The public entry point is :func:`backtest_grid_parallel`. It reuses the proven
shared-memmap helpers from the training module (``_materialize_shared`` /
``_open_shared`` handle the lazy WindowedX state tensor without re-expanding it).
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from copy import deepcopy

import numpy as np
import pandas as pd

from ..envs.stat_arb_env import StatArbEnv
from ..training.train import (
    _materialize_shared,
    _open_shared,
    _resolve_max_parallel,
    _shared_nbytes,
    _GridProgressView,
    _PKG_ROOT,
    release_training_memory,
)
from .backtest import backtest_segments, compute_metrics, maybe_normalize_env


def _load_model(algo: str, path: str):
    """Load a saved SB3 model with the correct algorithm class (worker-side)."""
    from stable_baselines3 import PPO, SAC, DQN
    cls = {"PPO": PPO, "SAC": SAC, "DQN": DQN}.get(str(algo).upper())
    if cls is None:
        raise ValueError(f"Unknown algorithm: {algo}")
    return cls.load(path)


def _backtest_one(task: dict) -> dict:
    """Backtest a single model in its own process and return its result dict.

    Streams ``start``/``progress`` events to ``task["status_q"]`` (if present) so
    the orchestrator can render a live training-style panel.
    """
    sh, dt, pa, mt = task["shapes"], task["dtypes"], task["paths"], task["meta"]

    status_q = task.get("status_q")
    idx = task.get("idx")

    def _emit(ev):
        if status_q is not None:
            try:
                status_q.put_nowait(ev)
            except Exception:
                pass

    total_bars = sum(hi - lo for lo, hi in task["segments"] if hi - lo >= 2) or 1
    _emit({"idx": idx, "event": "start", "total": int(total_bars)})

    def _progress(done, total):
        _emit({"idx": idx, "event": "progress", "step": int(done), "total": int(total)})

    def _open(key):
        return _open_shared(key, pa, sh, dt, mt)

    X = _open("X")
    R = _open("R")
    V = _open("V")
    pid = _open("P")
    ts_raw = _open("TS")
    ts = pd.DatetimeIndex(np.asarray(ts_raw)) if ts_raw is not None else None
    pids = np.asarray(pid) if pid is not None else None

    cfg_env = deepcopy(task["cfg_env"])
    cfg_env["transaction_costs"]["taker_bps"] = task["fee"]
    cfg_env["RL"] = task["cfg_rl"]  # lets a DQN eval env rebuild its action grid

    lb = task["lookback"]
    npt = task["n_pairs_total"]
    algo = task["algo"]
    mp = task["model_path"]
    tickers = task["tickers"]
    freq = task["freq"]

    def factory(lo, hi):
        pe = StatArbEnv(
            X[lo:hi], R[lo:hi], V[lo:hi], tickers, lb, cfg_env,
            frequency=freq, algorithm=algo,
            pair_ids=(pids[lo:hi] if pids is not None else None),
            n_pairs_total=npt,
        )
        return maybe_normalize_env(pe, mp)

    model = _load_model(algo, mp)
    ec, to, lev, act, rew, step_ts = backtest_segments(
        factory, task["segments"], model=model, timestamps=ts,
        progress_label=None,        # no stdout from workers; stream to the panel instead
        progress_cb=_progress,
    )
    metrics = compute_metrics(ec, freq, to, actions=act, rewards=rew)
    plot_ts = step_ts if len(step_ts) else (ts if ts is not None else pd.DatetimeIndex([]))
    return {
        "model_name": task["model_name"],
        "algorithm": algo,
        "frequency": freq,
        "fee_bps": task["fee"],
        "reward_type": task["reward_type"],
        "beta_name": task["beta_name"],
        "ts_label": task.get("ts_label", "ts_full"),
        "lookback": lb,
        "equity_curve": ec,
        "actions": act,
        "timestamps": plot_ts,
        **metrics,
    }


def backtest_grid_parallel(
    model_tasks: list[dict],
    test_by_freq: dict,
    segments_by_freq: dict,
    pair_ids_by_freq: dict,
    tickers: list,
    cfg: dict,
    n_pairs_total: int = 1,
    max_parallel="auto",
    verbose: bool = True,
) -> list[dict]:
    """Backtest many models concurrently; return a list of result dicts.

    Parameters
    ----------
    model_tasks : list of dict
        One per model, each with: ``algo``, ``freq``, ``fee``, ``model_path``,
        ``model_name``, ``reward_type``, ``beta_name``, ``lookback``.
    test_by_freq : dict
        ``freq -> (X_te, R_te, V_te, ts_te)`` test tensors (X_te may be a lazy
        WindowedX or a memmap; both share fine).
    segments_by_freq : dict
        ``freq -> list[(lo, hi)]`` half-open segment ranges (already subsampled).
    pair_ids_by_freq : dict
        ``freq -> pair_ids array`` (or None).
    cfg : dict
        Full CONFIG (``cfg["ENV"]`` / ``cfg["RL"]`` are passed to each worker).

    Results come back in completion order (not input order); the caller should
    not rely on ordering. Returns ``[]`` for an empty task list.
    """
    import concurrent.futures as cf
    import multiprocessing as mp

    if not model_tasks:
        return []

    tmpdir = tempfile.mkdtemp(prefix="rl_evalshare_")
    atexit.register(shutil.rmtree, tmpdir, ignore_errors=True)
    try:
        # 1. Materialize each frequency's test tensors to shared memmaps once.
        shared = {}
        for freq, (X_te, R_te, V_te, ts_te) in test_by_freq.items():
            d = os.path.join(tmpdir, freq)
            os.makedirs(d, exist_ok=True)
            ts_ns = pd.DatetimeIndex(ts_te).asi8.astype("int64")
            shared[freq] = _materialize_shared(
                {"X": X_te, "R": R_te, "V": V_te,
                 "P": pair_ids_by_freq.get(freq), "TS": ts_ns},
                d,
            )

        # 2. Build per-model tasks bound to their frequency's shared handles.
        tasks = []
        for m in model_tasks:
            freq = m["freq"]
            if freq not in shared or freq not in segments_by_freq:
                if verbose:
                    print(f"  ⚠️  skipping {m.get('model_name')} (no test data for {freq})")
                continue
            paths, shapes, dtypes, meta = shared[freq]
            tasks.append({
                **m,
                "paths": paths, "shapes": shapes, "dtypes": dtypes, "meta": meta,
                "segments": segments_by_freq[freq],
                "n_pairs_total": n_pairs_total, "tickers": tickers,
                "cfg_env": cfg["ENV"], "cfg_rl": cfg["RL"],
            })
        if not tasks:
            return []

        # 3. Stable ids + concurrency (reserve the largest tensor's page cache).
        import queue as _queue
        for i, t in enumerate(tasks):
            t["idx"] = i
        max_freq_bytes = max((_shared_nbytes(s) for s in shared.values()), default=0)
        n_par = _resolve_max_parallel(
            max_parallel, len(tasks), reserve_bytes=max_freq_bytes, gb_per_run=1.0,
        )
        os.environ["PYTHONPATH"] = _PKG_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

        if verbose:
            print(f"\n{'='*70}")
            print("PARALLEL BACKTEST")
            print(f"  models: {len(tasks)}  |  concurrent: {n_par}  "
                  f"|  shared test tensors: {max_freq_bytes/1e9:.1f} GB (largest freq)")
            print(f"{'='*70}")

        # 4. Run with the SAME live status panel as training (_GridProgressView):
        #    workers stream start/progress events over a Manager queue; the parent
        #    interleaves draining that queue with reaping finished futures, so each
        #    model's mini progress bar advances while long backtests are in flight.
        view_tasks = [
            {"idx": t["idx"], "algo": t["algo"], "freq": t["freq"], "fee": t["fee"],
             "models_dir": os.path.dirname(t["model_path"])}
            for t in tasks
        ]
        results = []
        manager = mp.Manager()
        status_q = manager.Queue()
        for t in tasks:
            t["status_q"] = status_q
        view = _GridProgressView(view_tasks, n_par, enabled=verbose, mode="eval")
        view.start()
        ctx = mp.get_context("spawn")
        try:
            with cf.ProcessPoolExecutor(max_workers=n_par, mp_context=ctx) as ex:
                futs = {ex.submit(_backtest_one, t): t for t in tasks}
                pending = set(futs)
                while pending:
                    while True:
                        try:
                            view.on_event(status_q.get_nowait())
                        except _queue.Empty:
                            break
                    finished, pending = cf.wait(
                        pending, timeout=0.5, return_when=cf.FIRST_COMPLETED)
                    for fut in finished:
                        t = futs[fut]
                        try:
                            res = fut.result()
                            results.append(res)
                            view.on_done(t["idx"], ok=True)
                            # Surface the TEST metrics in the panel (eval mode
                            # reads these off the row rather than a training log).
                            row = view.by_idx.get(t["idx"])
                            if row is not None:
                                row["sharpe"] = res.get("Sharpe")
                                row["metrics"] = {
                                    "FinalValue": res.get("FinalValue"),
                                    "MaxDrawdown": res.get("MaxDrawdown"),
                                    "CAGR": res.get("CAGR"),
                                }
                        except Exception as e:
                            view.on_done(t["idx"], ok=False, error=str(e))
                    view.render()
                while True:
                    try:
                        view.on_event(status_q.get_nowait())
                    except _queue.Empty:
                        break
                view.render(final=True)
        finally:
            manager.shutdown()

        if verbose:
            print(f"\n{'='*70}\nPARALLEL BACKTEST COMPLETE ({len(results)}/{len(tasks)})\n{'='*70}")
        return results
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        try:
            release_training_memory(verbose=False)
        except Exception:
            pass
