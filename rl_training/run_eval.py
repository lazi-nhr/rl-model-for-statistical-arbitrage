"""Standalone evaluation driver.

Re-runs the back-test for every trained model found on disk and writes the same
results CSV/JSON as the notebook, independently of the notebook kernel. Intended
for recovering results when the in-notebook evaluation cell stalls (the full 1m
back-test is memory- and compute-heavy).

Usage (from the rl_training directory):

    python run_eval.py                 # all frequencies in CONFIG["ENV"]["frequency"]
    python run_eval.py 5m 30m          # only the listed frequencies (skip 1m)
    EVAL_MAX_PARALLEL=2 python run_eval.py   # cap concurrent back-tests (default 2)
    EVAL_LIMIT=4 python run_eval.py    # back-test only the first 4 models (smoke test)

Run it from a plain terminal (not inside the IDE) and close other applications so
it does not compete for memory.
"""
import os
import sys
import json
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from config import CONFIG
from src.features import (
    load_tensors_from_cache, compute_segments, drop_outlier_segments, embargo_mask,
)
from src.evaluation.parallel_eval import backtest_grid_parallel

REPORTS_DIR = CONFIG["EVAL"].get("reports_dir", "./reports")
MODELS_DIR = CONFIG["IO"]["models_dir"]
TENSOR_BASE = os.path.join(CONFIG["DATA"]["cache_dir"], "tensors")
MAX_PARALLEL = int(os.environ.get("EVAL_MAX_PARALLEL", "2"))
LIMIT = int(os.environ.get("EVAL_LIMIT", "0")) or None

FREQS = sys.argv[1:] or list(CONFIG["ENV"]["frequency"])


def _date_mask(ts, start, end):
    s = pd.Timestamp(start).tz_localize("UTC")
    e = pd.Timestamp(end).tz_localize("UTC")
    ts = pd.DatetimeIndex(ts)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    return np.asarray((ts >= s) & (ts <= e))


def build_test_data(freqs):
    """Reconstruct the held-out test tensors, segments and pair ids per frequency."""
    test_by_freq, segments_by_freq, pair_ids_by_freq = {}, {}, {}
    tickers, n_pairs_total = None, 1
    for freq in freqs:
        cached = load_tensors_from_cache(os.path.join(TENSOR_BASE, freq))
        if cached is None:
            print(f"[{freq}] no tensor cache; skipping")
            continue
        X_all, R_all, V_all, meta = cached
        ts = pd.DatetimeIndex(meta["SAMPLE_TIMESTAMPS"])
        pid_all = meta.get("PAIR_IDS")
        lb = int(meta.get("lookback", CONFIG["ENV"]["lookback_window"]))
        if tickers is None:
            tickers = meta["TICKER_ORDER"]
            n_pairs_total = int(meta.get("N_PAIRS", 1))

        idx = np.where(_date_mask(ts, CONFIG["SPLITS"]["test"][0], CONFIG["SPLITS"]["test"][1]))[0]
        X_te, R_te, V_te, ts_te = X_all[idx], R_all[idx], V_all[idx], ts[idx]
        P_te = np.asarray(pid_all)[idx] if pid_all is not None else None

        keep = embargo_mask(ts_te, CONFIG["SPLITS"]["test"][0], lb, freq)
        X_te, R_te, V_te, ts_te = X_te[keep], R_te[keep], V_te[keep], pd.DatetimeIndex(ts_te)[keep]
        P_te = P_te[keep] if P_te is not None else None

        segs = compute_segments(ts_te, freq)
        if CONFIG["DATA"].get("exclude_outliers", False):
            segs, dropped = drop_outlier_segments(R_te, segs, float(CONFIG["DATA"].get("outlier_threshold", 0.15)))
            if dropped:
                print(f"[{freq}] dropped {dropped} outlier segment(s)")

        test_by_freq[freq] = (X_te, R_te, V_te, ts_te)
        segments_by_freq[freq] = segs
        pair_ids_by_freq[freq] = P_te
        print(f"[{freq}] test bars={len(R_te):,}  segments={len(segs)}  lookback={lb}")
    return test_by_freq, segments_by_freq, pair_ids_by_freq, tickers, n_pairs_total


def discover_models(models_dir, skip=("old",)):
    """Every model on disk: a directory with a model_card.json and a best/final zip."""
    out = []
    if not os.path.isdir(models_dir):
        return out
    for root, _dirs, files in os.walk(models_dir):
        parts = set(os.path.relpath(root, models_dir).split(os.sep))
        if (parts & set(skip)) or any("smoke" in p for p in parts):
            continue
        if "model_card.json" not in files:
            continue
        zips = {f for f in files if f.endswith(".zip")}
        pick = ("best_model.zip" if "best_model.zip" in zips
                else "best_sharpe_model.zip" if "best_sharpe_model.zip" in zips
                else next((f for f in sorted(zips) if f.endswith("_final.zip")), None))
        if not pick:
            continue
        try:
            card = json.load(open(os.path.join(root, "model_card.json")))
        except Exception:
            card = {}
        out.append({"model_path": os.path.join(root, pick), **card})
    return out


def _result_row(r):
    g = r.get
    return {
        "Algorithm": r["algorithm"], "Model": r["model_name"], "Freq": r["frequency"],
        "Fee (bps)": g("fee_bps", 0.0), "FinalValue": g("FinalValue", float("nan")),
        "CAGR": r["CAGR"], "Sharpe": r["Sharpe"], "Sortino": r["Sortino"],
        "MaxDD": r["MaxDrawdown"], "Calmar": r["Calmar"], "Vol": r["Volatility"],
        "HitRatio": r["HitRatio"], "Turnover": r["Turnover"],
        "ActAbsMean": g("ActionAbsMean", float("nan")), "ActMean": g("ActionMean", float("nan")),
        "ActStd": g("ActionStd", float("nan")), "ActMedian": g("ActionMedian", float("nan")),
        "%Long": g("PctLong", float("nan")), "%Short": g("PctShort", float("nan")),
        "%Flat": g("PctFlat", float("nan")), "RewMean": g("RewardMean", float("nan")),
        "RewSum": g("RewardSum", float("nan")), "RewStd": g("RewardStd", float("nan")),
        "RewSharpe": g("RewardPerStepSharpe", float("nan")),
    }


def main():
    print(f"Frequencies: {FREQS}  max_parallel={MAX_PARALLEL}  models_dir={MODELS_DIR}")
    test_by_freq, segments_by_freq, pair_ids_by_freq, tickers, n_pt = build_test_data(FREQS)
    if not test_by_freq:
        print("No test data; aborting.")
        return

    # Optional comma-separated filters via environment variables, e.g.
    #   REWARD=utility ALGO=PPO,SAC TS=50000 python run_eval.py 1m
    _algo_f = {a for a in os.environ.get("ALGO", "").replace(" ", "").split(",") if a}
    _reward_f = {r for r in os.environ.get("REWARD", "").replace(" ", "").split(",") if r}
    _ts_f = {t for t in os.environ.get("TS", "").replace(" ", "").split(",") if t}

    def _keep(m):
        if m.get("frequency") not in test_by_freq:
            return False
        if _algo_f and m.get("algorithm") not in _algo_f:
            return False
        if _reward_f and m.get("reward_type") not in _reward_f:
            return False
        if _ts_f and str(m.get("timesteps")) not in _ts_f:
            return False
        return True

    discovered = [m for m in discover_models(MODELS_DIR) if _keep(m)]
    _filt = [f"{k}={v}" for k, v in (("ALGO", _algo_f), ("REWARD", _reward_f), ("TS", _ts_f)) if v]
    print(f"Discovered {len(discovered)} model(s)"
          + (f" matching {', '.join(_filt)}" if _filt else " for the selected frequencies") + ".")

    lb_by_freq = {f: int(load_tensors_from_cache(os.path.join(TENSOR_BASE, f))[3].get("lookback",
                  CONFIG["ENV"]["lookback_window"])) for f in test_by_freq}
    model_tasks = []
    for m in discovered:
        freq = m["frequency"]
        tag = m.get("tag", "")
        ts_label = (f"ts{m['timesteps']}" if m.get("timesteps")
                    else (f"ts{tag.split('_ts')[1]}" if "_ts" in tag else "ts_full"))
        model_tasks.append({
            "algo": m.get("algorithm"), "freq": freq, "fee": m.get("fee_bps"),
            "model_path": m["model_path"],
            "model_name": f"{m.get('beta_name','standard')}_{m.get('reward_type')}_"
                          f"{m.get('algorithm')}_{freq}_fee{m.get('fee_bps')}bps"
                          + ("" if ts_label == "ts_full" else f"_{ts_label}"),
            "reward_type": m.get("reward_type"), "beta_name": m.get("beta_name", "standard"),
            "ts_label": ts_label, "lookback": lb_by_freq.get(freq, CONFIG["ENV"]["lookback_window"]),
        })
    if LIMIT:
        model_tasks = model_tasks[:LIMIT]
        print(f"EVAL_LIMIT set: back-testing only {len(model_tasks)} model(s).")

    if not model_tasks:
        print("No models to evaluate.")
        return

    results = backtest_grid_parallel(
        model_tasks, test_by_freq, segments_by_freq, pair_ids_by_freq,
        tickers=tickers, cfg=CONFIG, n_pairs_total=n_pt,
        max_parallel=MAX_PARALLEL, verbose=True,
    )

    os.makedirs(REPORTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame([_result_row(r) for r in results])
    csv_path = os.path.join(REPORTS_DIR, f"results_{stamp}.csv")
    df.to_csv(csv_path, index=False)

    json_rows = [{k: (float(v) if isinstance(v, (np.floating, float)) else v)
                  for k, v in r.items() if k not in ("equity_curve", "actions", "timestamps")}
                 for r in results]
    json_path = os.path.join(REPORTS_DIR, f"results_{stamp}.json")
    json.dump(json_rows, open(json_path, "w"), indent=2, default=str)

    print(f"\nEvaluated {len(results)} model(s).")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
