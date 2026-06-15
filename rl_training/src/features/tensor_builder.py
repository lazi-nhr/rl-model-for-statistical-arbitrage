"""
tensor_builder.py — Data loading, feature panel creation, resampling,
and state-tensor construction.

Supports building tensors at arbitrary frequencies by resampling the
base 1-minute panel before tensor construction.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import re
import sys
import traceback
from typing import Optional, Set, Tuple

import numpy as np
import pandas as pd
import pytz
from gdown import download as gdown_download
from tqdm import tqdm

# Import config for outlier handling
try:
    from config import CONFIG
except ImportError:
    CONFIG = {"ENV": {}}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def download_file(file_name: str, file_id: str, out_dir: str):
    """Download a file from Google Drive if not already cached."""
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, f"{file_name}.csv")
    if os.path.exists(out_path):
        print(f"Skipping download. File {file_name} already exists in cache.")
        return out_path
    try:
        print(f"Downloading {file_name} -> {out_path}")
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown_download(url, out_path, quiet=False, use_cookies=False, verify=True)
        print("Download complete.")
        return out_path
    except Exception as e:
        sys.stdout.write(f"Download failed for {file_name}: {e}\n")
        sys.stdout.flush()
        return None


def load_csv_to_df(
    path: str,
    sep: str = ",",
    timestamp_index_col: str | None = "datetime",
    encoding: str = "utf-8-sig",
    **kw,
) -> pd.DataFrame:
    """Load CSV into a DataFrame with datetime index."""
    print("     Loading dataset (ca. 10 seconds)...")
    head = pd.read_csv(path, sep=sep, encoding=encoding, nrows=0)
    if timestamp_index_col and timestamp_index_col in head.columns:
        kw["parse_dates"] = [timestamp_index_col]
    df = pd.read_csv(path, sep=sep, encoding=encoding, engine="pyarrow", **kw)
    df = df.set_index("datetime")
    print("     Dataset loaded.")
    return df


# ---------------------------------------------------------------------------
# Feature structure identification
# ---------------------------------------------------------------------------

def identify_assets_features_pairs(
    df: pd.DataFrame,
    single_asset_format: str,
    pair_feature_format: str,
) -> tuple[list[str], list[str], list[str], list[tuple[str, str]]]:
    """Identify assets, single-asset features, pair features, and pairs."""

    def _fmt_to_re(fmt: str) -> re.Pattern:
        esc = re.escape(fmt)
        def _repl(m):
            n = m.group(1)
            cc = r"[A-Za-z0-9_]+" if "FEATURE" in n.upper() else r"[A-Za-z0-9]+"
            return f"(?P<{n}>{cc})"
        esc = re.sub(r"\\\{(\w+)\\\}", _repl, esc)
        return re.compile(f"^{esc}$")

    sp = _fmt_to_re(single_asset_format)
    pp = _fmt_to_re(pair_feature_format)
    gp = re.compile(r"^(?P<ASSET>[A-Za-z0-9]+)_(?P<FEATURE>[A-Za-z0-9_]+)$")

    assets: Set[str] = set()
    single_feats: Set[str] = set()
    pair_feats: Set[str] = set()
    pairs: Set[Tuple[str, str]] = set()

    lit = None
    if "{FEATURE}" not in single_asset_format:
        lit = single_asset_format.replace("{ASSET}", "").lstrip("_")

    skip = {"timestamp", "datetime", "date"}
    for col in df.columns:
        if col in skip:
            continue
        m = pp.match(col)
        if m:
            a1, a2, f = m.group("ASSET1"), m.group("ASSET2"), m.group("FEATURE")
            assets.update((a1, a2))
            pairs.add(tuple(sorted((a1, a2))))
            pair_feats.add(f)
            continue
        m = sp.match(col)
        if m:
            assets.add(m.group("ASSET"))
            f = m.groupdict().get("FEATURE") or lit
            if f:
                single_feats.add(f)
            continue
        m = gp.match(col)
        if m:
            assets.add(m.group("ASSET"))
            single_feats.add(m.group("FEATURE"))

    return sorted(assets), sorted(single_feats), sorted(pair_feats), sorted(pairs)


# ---------------------------------------------------------------------------
# Feature panel
# ---------------------------------------------------------------------------

def create_feature_panel(
    df: pd.DataFrame,
    assets: list[str],
    single_asset_features: list[str],
    pair_features: list[str],
    asset_pairs: list[tuple[str, str]],
    pair_feature_format: str,
    timestamp_col: str | None = "datetime",
    forward_fill: bool | None = None,
    drop_na_after_ffill: bool | None = None,
) -> pd.DataFrame:
    """Assemble a MultiIndex feature panel.

    ``forward_fill`` / ``drop_na_after_ffill`` default to the values in
    ``CONFIG["DATA"]``. Forward-filling fills interior gaps (e.g. a feature's
    rolling-window warm-up or sporadic missing bars) so that per-pair interval
    validity is governed by whether the pair has *started*, not by isolated
    NaNs. Without this the strict validity filter discards almost every
    interval and the experiment collapses to a single pair.
    """
    data_cfg = CONFIG.get("DATA", {}) if isinstance(CONFIG, dict) else {}
    if forward_fill is None:
        forward_fill = data_cfg.get("forward_fill", True)
    if drop_na_after_ffill is None:
        drop_na_after_ffill = data_cfg.get("drop_na_after_ffill", True)
    if timestamp_col and timestamp_col in df.columns:
        wdf = df.set_index(timestamp_col)
    else:
        wdf = df
        if not isinstance(wdf.index, pd.DatetimeIndex):
            raise ValueError("Need DatetimeIndex or timestamp_col.")

    if wdf.index.tz is None:
        wdf.index = wdf.index.tz_localize("UTC")
    elif wdf.index.tz != pytz.UTC:
        wdf.index = wdf.index.tz_convert("UTC")

    cols, series = [], []
    for asset in assets:
        for feat in single_asset_features:
            cn = f"{asset}_{feat}"
            if cn in wdf.columns:
                series.append(wdf[cn])
                cols.append((asset, feat))

    for a1, a2 in asset_pairs:
        for feat in pair_features:
            cn = pair_feature_format.format(ASSET1=a1, ASSET2=a2, FEATURE=feat)
            if cn in wdf.columns:
                series.append(wdf[cn])
                cols.append((f"{a1}_{a2}", feat))

    if not series:
        raise ValueError("No matching feature columns found.")

    panel = pd.concat(series, axis=1)
    panel.columns = pd.MultiIndex.from_tuples(cols, names=["asset", "feature"])

    if forward_fill:
        # Forward-fill only (past -> present); never introduces look-ahead.
        panel = panel.sort_index().ffill()
    if drop_na_after_ffill:
        # Drop only leading rows that are still entirely empty (before any data
        # exists). Per-pair leading NaNs that remain are handled correctly by
        # is_timeframe_valid, which evaluates each (pair, interval) separately.
        panel = panel.dropna(how="all")

    return panel


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

_OHLCV_AGGS = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}


def _normalize_pandas_freq_alias(freq: str) -> str:
    """Normalize shorthand frequency aliases to pandas-safe values."""
    if not isinstance(freq, str):
        return freq
    f = freq.strip().lower()
    # In pandas, "m" is month-end; use "min" for minutes.
    m = re.fullmatch(r"(\d+)m", f)
    if m:
        return f"{m.group(1)}min"
    return freq


def resample_panel(
    panel: pd.DataFrame,
    target_freq: str,
    base_freq: str = "1m",
) -> pd.DataFrame:
    """
    Resample a 1-minute panel to a coarser frequency.

    OHLCV columns get appropriate aggregation (first/max/min/last/sum).
    Everything else is downsampled with 'last'.
    """
    target_freq_norm = _normalize_pandas_freq_alias(target_freq)
    base_freq_norm = _normalize_pandas_freq_alias(base_freq)

    if target_freq_norm == base_freq_norm:
        return panel

    # Determine aggregation per column
    agg_map = {}
    for col in panel.columns:
        feat_name = col[1].lower() if isinstance(col, tuple) else col.lower()
        agg_map[col] = _OHLCV_AGGS.get(feat_name, "last")

    resampled = panel.resample(target_freq_norm).agg(agg_map)
    resampled = resampled.dropna(how="all")
    return resampled


# ---------------------------------------------------------------------------
# Time intervals
# ---------------------------------------------------------------------------

def build_time_intervals(
    df: pd.DataFrame,
    window: str,
    step: Optional[str] = None,
    timestamp_col: str = "datetime",
    include_last_partial: bool = False,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    W = pd.Timedelta(window)
    S = pd.Timedelta(step) if step else W

    if timestamp_col in df.columns:
        ts = pd.to_datetime(df[timestamp_col]).dropna().sort_values()
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = pd.Series(df.index).dropna().sort_values()
    else:
        raise ValueError("No timestamp found.")

    if ts.empty:
        return []

    t_min, t_max = ts.iloc[0], ts.iloc[-1]
    intervals, cur = [], t_min
    while cur < t_max:
        end = cur + W
        if end <= t_max:
            intervals.append((cur, end))
        elif include_last_partial:
            intervals.append((cur, t_max))
            break
        else:
            break
        cur += S
    return intervals


def is_timeframe_valid(
    df: pd.DataFrame,
    pair: tuple[str, str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    feature_name: str,
    pair_feature_format: str,
    timestamp_col: str | None = "datetime",
    max_nan_frac: float = 0.0,
) -> bool:
    """Validity of a (pair, interval).

    ``max_nan_frac`` is the fraction of NaNs tolerated in the feature column
    over the window (default 0.0 = the original strict behaviour). A small
    tolerance is a robustness backstop for residual gaps after forward-filling.
    """
    # Construct column identifier
    pair_str = f"{pair[0]}_{pair[1]}"
    
    # For MultiIndex columns, use tuple; otherwise use string
    if isinstance(df.columns, pd.MultiIndex):
        col = (pair_str, feature_name)
    else:
        col = pair_feature_format.format(ASSET1=pair[0], ASSET2=pair[1], FEATURE=feature_name)
    
    # Check if column exists in dataframe
    if col not in df.columns:
        return False
    
    ts = df[timestamp_col] if (timestamp_col and timestamp_col in df.columns) else df.index
    mask = (ts >= start) & (ts < end)
    if mask.sum() == 0:
        return False
    sub = df.loc[mask, col]
    if len(sub) == 0:
        return False
    return float(sub.isna().mean()) <= max_nan_frac


def compute_active_intervals(
    df: pd.DataFrame,
    asset_pairs: list[tuple[str, str]],
    window: str,
    step: Optional[str],
    pair_feature_format: str,
    beta_feature: str = "beta",
    min_coverage: float = 0.99,
    timestamp_col: str | None = "datetime",
    include_last_partial: bool = False,
    verbose: bool = True,
) -> dict:
    """Per-(pair, interval) validity from the RAW pair-selection feature.

    This restores the dataset's rolling top-K active-pair selection. A
    ``(pair, interval)`` is kept only when the pair's **raw** ``beta`` (the
    ``beta_feature`` column) is present for at least ``min_coverage`` of the
    window — i.e. the pair is genuinely selected/cointegrated then.

    ``df`` MUST be the raw, NON-forward-filled features (one ``ASSET1_ASSET2_beta``
    column per pair). The usual validity path runs on a forward-filled panel,
    which marks a pair active forever once it has ever been selected, inflating
    the episode set from the real ~K-per-day to all pairs every day. Selection is
    day-aligned in this dataset (a pair is active for a whole calendar day or not
    at all), so ``min_coverage`` near 1.0 reproduces it exactly.

    Returns ``{pair: [(start, end), ...]}`` like ``get_valid_intervals`` — same
    interval grid, so it is a drop-in replacement. The active-day set is
    frequency-independent, so compute it once (at the base frequency) and reuse.
    """
    pair_cols = {}
    for (a1, a2) in asset_pairs:
        col = pair_feature_format.format(ASSET1=a1, ASSET2=a2, FEATURE=beta_feature)
        if col in df.columns:
            pair_cols[(a1, a2)] = col

    if timestamp_col and timestamp_col in df.columns:
        bdf = df.set_index(timestamp_col)
    else:
        bdf = df
    if not isinstance(bdf.index, pd.DatetimeIndex):
        raise ValueError("compute_active_intervals needs a DatetimeIndex or timestamp_col.")
    bdf = bdf[list(pair_cols.values())]
    if bdf.index.tz is None:
        bdf = bdf.tz_localize("UTC")
    elif bdf.index.tz != pytz.UTC:
        bdf = bdf.tz_convert("UTC")
    bdf = bdf.sort_index()

    # Intervals on the same grid get_valid_intervals uses (timestamp_col absent
    # from columns => build_time_intervals falls back to the index).
    intervals = build_time_intervals(
        bdf, window, step, timestamp_col="__index__",
        include_last_partial=include_last_partial,
    )
    notna = bdf.notna()
    idx = bdf.index
    valid = {p: [] for p in asset_pairs}
    for s, e in intervals:
        lo = int(idx.searchsorted(s, side="left"))
        hi = int(idx.searchsorted(e, side="left"))
        if hi <= lo:
            continue
        cov = notna.iloc[lo:hi].mean(axis=0)   # fraction non-NaN per pair column
        for p, col in pair_cols.items():
            if float(cov.get(col, 0.0)) >= min_coverage:
                valid[p].append((s, e))

    if verbose:
        tot = sum(len(v) for v in valid.values())
        active = sum(1 for v in valid.values() if v)
        print(f"  Active-pair selection: {tot} (pair, interval) episodes across "
              f"{active}/{len(asset_pairs)} pairs (raw '{beta_feature}', "
              f"coverage>={min_coverage}).")
    return valid


# ---------------------------------------------------------------------------
# State tensor construction
# ---------------------------------------------------------------------------

class WindowedX:
    """Lazy windowed view over a compact 2-D feature panel.

    The state tensor the env consumes is, per sample, an ``(n_features,
    lookback)`` window of consecutive feature rows. Materializing every window
    explodes storage ~``lookback``× because consecutive samples overlap by
    ``lookback - 1`` rows (at 1m this is ~150-200 GB and does not fit on disk).
    Instead we keep each interval's feature rows ONCE in ``F`` (shape
    ``(M, n_features)``) plus a per-sample ``win_start`` index; the window for
    sample ``i`` is ``F[win_start[i] : win_start[i] + lookback].T``.

    This object quacks like the old float32 array of shape ``(n_samples, 1,
    n_features, lookback)`` for every access pattern the pipeline uses:

      * ``.shape`` / ``.dtype`` / ``.ndim`` / ``len()``
      * sample selection ``X[idx]`` (int array / bool mask / slice) -> sub-view
      * window read ``X[i, 0, :, :]``  -> ``(n_features, lookback)`` float32
      * scalar read ``X[i, 0, j, -1]`` -> float

    ``F`` is shared (never copied) across sub-views and, via memmap, across
    processes — only the small ``win_start`` array differs between splits.
    """

    def __init__(self, F, win_start, lookback):
        self.F = F                                          # (M, n_features) float32
        self.win_start = np.asarray(win_start, dtype=np.int64)
        self.lookback = int(lookback)
        self.dtype = np.dtype(np.float32)

    @property
    def n_features(self):
        return int(self.F.shape[1])

    @property
    def shape(self):
        return (len(self.win_start), 1, self.n_features, self.lookback)

    @property
    def ndim(self):
        return 4

    @property
    def nbytes(self):
        # Footprint of what's actually stored (panel + index), not the
        # would-be expanded windows.
        return int(np.asarray(self.F).nbytes) + int(self.win_start.nbytes)

    def __len__(self):
        return len(self.win_start)

    def _window(self, i):
        s = int(self.win_start[i])
        # Fail loudly on a bad window index rather than letting NumPy silently
        # truncate the slice (which would return a mis-shaped (n_features, <lookback)
        # window and surface much later as an obscure obs-shape error).
        if s < 0 or s + self.lookback > len(self.F):
            raise IndexError(
                f"WindowedX window {i} out of bounds: win_start={s}, "
                f"lookback={self.lookback}, F rows={len(self.F)}"
            )
        # (lookback, n_features) -> (n_features, lookback)
        return np.asarray(self.F[s : s + self.lookback]).T.astype(np.float32, copy=False)

    def __getitem__(self, key):
        # Sample-subset selection: X[idx] (slice / int array / bool mask).
        if not isinstance(key, tuple):
            if isinstance(key, (int, np.integer)):
                return self._window(int(key))[None, :, :]
            return WindowedX(self.F, self.win_start[key], self.lookback)
        # Element / window access: X[i, slot, ...]. Slot (key[1]) is always 0.
        win = self._window(int(key[0]))                     # (n_features, lookback)
        rest = key[2:]
        return win if not rest else win[rest]


def build_feature_panel_for_interval(
    panel: pd.DataFrame,
    pair: tuple,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lookback: int,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[list]]:
    """Compact per-interval feature panel + per-sample returns/vol/timestamps.

    Returns ``(F, R, VOL, timestamps)`` where:
      * ``F``   : ``(window_len, n_feats)`` float32 — the interval's feature rows
        ONCE, columns ordered ``pair_feats | asset1_feats | asset2_feats``.
      * ``R``   : ``(n_samples, 2)`` per-sample log returns (``n_samples =
        window_len - lookback``).
      * ``VOL`` : ``(n_samples, 1)``.
      * ``timestamps`` : list of length ``n_samples``.

    Sample ``i``'s state window is ``F[i : i + lookback].T`` — i.e. exactly the
    ``X[i, 0, :, :]`` the expanded builder produced — so this is the compact
    on-disk source that :class:`WindowedX` slices at read time.
    """
    asset1, asset2 = pair
    pair_str = f"{asset1}_{asset2}"

    pair_cols = [c for c in panel.columns if c[0] == pair_str]
    a1_cols = [c for c in panel.columns if c[0] == asset1]
    a2_cols = [c for c in panel.columns if c[0] == asset2]

    if not pair_cols:
        return None, None, None, None

    all_cols = pair_cols + a1_cols + a2_cols

    pair_feats = sorted({c[1] for c in pair_cols})
    a1_feats = sorted({c[1] for c in a1_cols})
    a2_feats = sorted({c[1] for c in a2_cols})

    if "spreadNorm" not in pair_feats:
        return None, None, None, None
    if "close" not in a1_feats or "close" not in a2_feats:
        return None, None, None, None

    # Ensure start and end are timezone-aware UTC Timestamps
    start = pd.Timestamp(start)
    start = start.tz_convert("UTC") if start.tz else start.tz_localize("UTC")
    end = pd.Timestamp(end)
    end = end.tz_convert("UTC") if end.tz else end.tz_localize("UTC")

    # End-exclusive window on the (sorted) panel index. searchsorted is
    # O(log n) vs. the O(n) full-index boolean scan this used to do on *every*
    # (pair, interval) call — at 1m that scan dominated build time, since each
    # pair has hundreds of daily windows and the index is ~500k rows. Fall back
    # to a boolean mask if the index isn't monotonic (searchsorted needs it).
    idx = panel.index
    if idx.is_monotonic_increasing:
        lo = int(idx.searchsorted(start, side="left"))
        hi = int(idx.searchsorted(end, side="left"))
        sub = panel.iloc[lo:hi]
    else:
        m = (idx >= start) & (idx < end)
        sub = panel.loc[m]
    wts = sub.index

    if len(sub) < lookback + 1:
        return None, None, None, None

    vals = sub[all_cols].to_numpy()
    n_samples = len(sub) - lookback

    col_idx = {c: i for i, c in enumerate(all_cols)}
    feat_idxs = (
        [col_idx[(pair_str, f)] for f in pair_feats]
        + [col_idx[(asset1, f)] for f in a1_feats]
        + [col_idx[(asset2, f)] for f in a2_feats]
    )
    feat_idxs = np.asarray(feat_idxs, dtype=np.int64)

    spread_idx = col_idx.get((pair_str, "spreadNorm"), -1)
    spread_vol_idx = col_idx.get((pair_str, "spreadNormVol"), -1)
    c1_idx = col_idx.get((asset1, "close"), -1)
    c2_idx = col_idx.get((asset2, "close"), -1)

    eps = 1e-12

    # ----- Compact feature panel (window_len, n_feats) -----
    # Feature columns in pair|asset1|asset2 order. The env reconstructs each
    # sample's (n_feats, lookback) window by slicing lookback consecutive rows.
    F = vals[:, feat_idxs].astype(np.float32, copy=True)
    # Keep tensors numerically safe even if upstream features have gaps.
    np.nan_to_num(F, copy=False, nan=0.0, posinf=1e6, neginf=-1e6)

    # ----- Per-step log returns of each leg (scale-free; vectorized) -----
    R = np.zeros((n_samples, 2), dtype=np.float32)
    if c1_idx != -1 and c2_idx != -1:
        for leg, c in ((0, c1_idx), (1, c2_idx)):
            prices = vals[:, c].astype(np.float64)
            prev = prices[lookback - 1 : lookback - 1 + n_samples]
            cur = prices[lookback : lookback + n_samples]
            ok = np.isfinite(prev) & np.isfinite(cur) & (prev > 0) & (cur > 0)
            R[ok, leg] = np.log((cur[ok] + eps) / (prev[ok] + eps)).astype(np.float32)

    # ----- Vol proxy for slippage scaling (vectorized) -----
    # Prefer a dedicated feature if present; else fall back to rolling std of spreadNorm.
    VOL = np.zeros((n_samples, 1), dtype=np.float32)
    if spread_vol_idx != -1:
        v = vals[:, spread_vol_idx][lookback - 1 : lookback - 1 + n_samples]
        VOL[:, 0] = np.where(np.isfinite(v), np.abs(v), 0.0)
    elif spread_idx != -1:
        spread_windows = np.lib.stride_tricks.sliding_window_view(
            vals[:, spread_idx], lookback
        )[:n_samples]
        with np.errstate(invalid="ignore"):
            v = np.nanstd(spread_windows, axis=1)
        VOL[:, 0] = np.where(np.isfinite(v), v, 0.0)

    timestamps = wts[lookback : lookback + n_samples].tolist()
    return F, R, VOL, timestamps


def build_state_tensor_for_interval(
    panel: pd.DataFrame,
    pair: tuple,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lookback: int,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[list]]:
    """Build the *expanded* (X, R, VOL, timestamps) for one interval / pair.

    Back-compat wrapper around :func:`build_feature_panel_for_interval` that
    materializes the full ``(n_samples, 1, n_feats, lookback)`` window tensor.
    The build pipeline no longer uses this (it streams the compact panel via
    :func:`build_all_tensors`); kept for external callers / tests.
    """
    F, R, VOL, timestamps = build_feature_panel_for_interval(panel, pair, start, end, lookback)
    if F is None:
        return None, None, None, None
    n_samples = len(R)
    # (window_len, n_feats) -> (n_samples, n_feats, lookback): windows[i, j, k] = F[i+k, j]
    windows = np.lib.stride_tricks.sliding_window_view(F, lookback, axis=0)[:n_samples]
    X = windows[:, None, :, :].astype(np.float32, copy=True)
    return X, R, VOL, timestamps


# ---------------------------------------------------------------------------
# Full tensor build + cache
# ---------------------------------------------------------------------------

def build_all_tensors(
    panel: pd.DataFrame,
    valid_intervals_per_pair: dict,
    lookback: int,
    cache_dir: str | None = None,
    config_for_hash: dict | None = None,
    asset_pairs: list | None = None,
):
    """
    Build X_all, R_all, VOL_all from panel and valid intervals.

    Returns (X_all, R_all, VOL_all, metadata_dict).
    """
    ensure_dir(cache_dir or ".")

    all_timestamps = []
    pid_chunks = []            # per-sample global pair index (int32, small)
    win_chunks = []            # per-sample start row into the compact F panel
    pair_order = []            # "ASSET1_ASSET2" strings in pair-id order
    ticker_set = set()
    pairs_with_data = set()
    total_samples = 0          # number of (pair, interval) samples
    total_rows = 0             # number of rows written to the compact F panel
    n_feats = None

    # Stream each interval's COMPACT feature panel straight to disk. Storing the
    # expanded (n_samples, 1, n_feats, lookback) windows duplicates every feature
    # value ~lookback× (consecutive samples overlap by lookback-1 rows) — at 1m
    # that is ~150-200 GB and does not fit on disk. Instead we write each
    # interval's (window_len, n_feats) rows ONCE to defi_F_mmap.dat plus a
    # per-sample win_start index; the env (via WindowedX) slices the window at
    # read time. This is ~lookback× smaller (~3-4 GB at 1m) and never holds the
    # whole dataset in RAM (peak ~one interval).
    streaming = bool(cache_dir)
    if streaming:
        fpath = os.path.join(cache_dir, "defi_F_mmap.dat")
        rp = os.path.join(cache_dir, "defi_R_mmap.dat")
        vp = os.path.join(cache_dir, "defi_VOL_mmap.dat")
        pp = os.path.join(cache_dir, "defi_PID_mmap.dat")
        wp = os.path.join(cache_dir, "defi_WIN_mmap.dat")
        ff = open(fpath, "wb")
        fr = open(rp, "wb")
        fv = open(vp, "wb")
        fpid = open(pp, "wb")
        fwin = open(wp, "wb")
    else:
        all_F, all_R, all_V = [], [], []

    try:
        for pair, ivs in tqdm(valid_intervals_per_pair.items(), desc="Building tensors", unit="pair"):
            ticker_set.update(pair)
            pair_str = f"{pair[0]}_{pair[1]}"
            pair_id = len(pair_order)
            pair_order.append(pair_str)
            for start, end in ivs:
                F, R, V, ts = build_feature_panel_for_interval(panel, pair, start, end, lookback)
                if F is None:
                    continue
                n = len(R)                              # samples in this interval
                win_len = len(F)                        # == n + lookback
                if n_feats is None:
                    n_feats = F.shape[1]
                pid = np.full(n, pair_id, dtype=np.int32)
                # Sample i's window is F[win_start[i] : win_start[i] + lookback];
                # within this interval that is the global row offset + i.
                win_start = (total_rows + np.arange(n, dtype=np.int64))
                if streaming:
                    # tobytes() emits C-order regardless of view layout; the
                    # concatenation of per-interval byte blocks is byte-identical
                    # to one big C-contiguous array along axis 0.
                    ff.write(np.ascontiguousarray(F, dtype=np.float32).tobytes())
                    fr.write(np.ascontiguousarray(R, dtype=np.float32).tobytes())
                    fv.write(np.ascontiguousarray(V, dtype=np.float32).tobytes())
                    fpid.write(pid.tobytes())
                    fwin.write(win_start.tobytes())
                else:
                    all_F.append(np.ascontiguousarray(F, dtype=np.float32))
                    all_R.append(R)
                    all_V.append(V)
                pid_chunks.append(pid)
                win_chunks.append(win_start)
                all_timestamps.extend(ts)
                total_samples += n
                total_rows += win_len
                pairs_with_data.add(pair_str)
    finally:
        if streaming:
            for f in (ff, fr, fv, fpid, fwin):
                f.close()

    if total_samples == 0:
        raise ValueError("No valid tensor data created.")

    all_features = set()
    for ps in pairs_with_data:
        all_features.update(c[1] for c in panel.columns if c[0] == ps)

    PAIR_IDS = np.concatenate(pid_chunks, axis=0).astype(np.int32)
    WIN_START = np.concatenate(win_chunks, axis=0).astype(np.int64)
    del pid_chunks, win_chunks

    if streaming:
        # Reopen the freshly written files as memmaps now that the totals (hence
        # shapes) are known. Data is already on disk; this just maps it.
        F_all = np.memmap(fpath, dtype="float32", mode="r", shape=(total_rows, n_feats))
        R_all = np.memmap(rp, dtype="float32", mode="r+", shape=(total_samples, 2))
        V_all = np.memmap(vp, dtype="float32", mode="r", shape=(total_samples, 1))
    else:
        F_all = np.concatenate(all_F, axis=0)
        R_all = np.concatenate(all_R, axis=0)
        V_all = np.concatenate(all_V, axis=0)
        del all_F, all_R, all_V
    gc.collect()

    # The state tensor is a lazy windowed view over the compact panel: X[i,0,:,:]
    # = F_all[WIN_START[i] : WIN_START[i] + lookback].T  (n_feats, lookback).
    X_all = WindowedX(F_all, WIN_START, lookback)
    lb = lookback

    # Apply outlier handling to returns, then PERSIST the clipped values.
    # apply_outlier_handling returns a clipped *copy*; the raw returns were
    # already written + flushed to defi_R_mmap.dat above, so the copy must be
    # written back into the memmap (and re-flushed) — otherwise the cache keeps
    # the RAW returns and load_tensors_from_cache serves outliers despite
    # outlier_handling being enabled. (No-op write-back for the disabled/"none"
    # path, where apply_outlier_handling returns R_all unchanged.)
    outlier_cfg = CONFIG.get("ENV", {}).get("outlier_handling", {})
    R_clipped, outlier_stats = apply_outlier_handling(R_all, outlier_cfg)
    if R_clipped is not R_all:
        R_all[:] = R_clipped
        if hasattr(R_all, "flush"):
            R_all.flush()
    
    FEAT_ORDER = sorted(all_features)
    TICKER_ORDER = sorted(ticker_set)
    SAMPLE_TIMESTAMPS = pd.DatetimeIndex(all_timestamps)

    meta = {
        "FEAT_ORDER": FEAT_ORDER,
        "TICKER_ORDER": TICKER_ORDER,
        "SAMPLE_TIMESTAMPS": SAMPLE_TIMESTAMPS,
        "PAIR_ORDER": pair_order,
        "PAIR_IDS": PAIR_IDS,
        "N_PAIRS": len(pair_order),
        # X is a lazy windowed view (WindowedX); X_shape is its logical expanded
        # shape, while the data actually lives in the compact F panel + win index.
        "X_shape": X_all.shape,
        "F_shape": (total_rows, n_feats),
        "WIN_shape": (total_samples,),
        "R_shape": R_all.shape,
        "VOL_shape": V_all.shape if hasattr(V_all, "shape") else (total_samples, 1),
        "PID_shape": (total_samples,),
        "lookback": lb,
        "n_features": n_feats,
        "created_at": pd.Timestamp.now().isoformat(),
        "outlier_stats": outlier_stats,
    }

    if cache_dir:
        if config_for_hash:
            cfg_str = json.dumps(config_for_hash, sort_keys=True, default=str)
            meta["config_hash"] = hashlib.md5(cfg_str.encode()).hexdigest()[:12]
            meta["config"] = config_for_hash
        # Persist everything except the bulky per-sample arrays, which live in
        # their own memmaps (PAIR_IDS is reloaded from defi_PID_mmap.dat).
        meta_to_pickle = {k: v for k, v in meta.items() if k != "PAIR_IDS"}
        with open(os.path.join(cache_dir, "tensor_metadata.pkl"), "wb") as f:
            pickle.dump(meta_to_pickle, f)

    print(f"Tensors built: X={X_all.shape}, R={R_all.shape}, VOL={V_all.shape if hasattr(V_all,'shape') else 'N/A'}")
    return X_all, R_all, V_all, meta


def apply_outlier_handling(R_all: np.ndarray, config: dict) -> tuple[np.ndarray, dict]:
    """
    Apply outlier handling to returns array using winsorization or z-score clipping.
    
    Args:
        R_all: Returns array of shape (n_samples, 2)
        config: Outlier config dict with keys: enabled, method, percentile_lower, percentile_upper, zscore_threshold
    
    Returns:
        (R_clipped, stats_dict) with clipped returns and statistics
    """
    if not config.get("enabled", True):
        return R_all, {"method": "none", "samples_clipped": 0}
    
    R_work = R_all.copy() if isinstance(R_all, np.ndarray) else np.array(R_all, dtype="float32")
    method = config.get("method", "winsorize")
    
    original_min, original_max = np.nanmin(R_work), np.nanmax(R_work)
    samples_clipped = 0
    
    if method == "winsorize":
        # Percentile-based clipping
        lower_pct = config.get("percentile_lower", 1)
        upper_pct = config.get("percentile_upper", 99)
        
        lower_bound = np.nanpercentile(R_work, lower_pct)
        upper_bound = np.nanpercentile(R_work, upper_pct)
        
        before_clipped = np.sum(np.isfinite(R_work) & ((R_work < lower_bound) | (R_work > upper_bound)))
        R_work = np.clip(R_work, lower_bound, upper_bound)
        samples_clipped = before_clipped
        
        method_label = f"winsorize ({lower_pct}-{upper_pct}%ile)"
        bounds = (lower_bound, upper_bound)
        
    elif method == "zscore":
        # Z-score based clipping
        threshold = config.get("zscore_threshold", 3.0)
        mean = np.nanmean(R_work)
        std = np.nanstd(R_work)
        
        lower_bound = mean - threshold * std
        upper_bound = mean + threshold * std
        
        before_clipped = np.sum(np.isfinite(R_work) & ((R_work < lower_bound) | (R_work > upper_bound)))
        R_work = np.clip(R_work, lower_bound, upper_bound)
        samples_clipped = before_clipped
        
        method_label = f"zscore ({threshold}σ)"
        bounds = (lower_bound, upper_bound)
    else:
        return R_all, {"method": "unknown", "samples_clipped": 0}
    
    clipped_min, clipped_max = np.nanmin(R_work), np.nanmax(R_work)
    
    stats = {
        "method": method_label,
        "samples_clipped": int(samples_clipped),
        "clipped_pct": 100 * samples_clipped / R_work.size if R_work.size > 0 else 0.0,
        "original_range": (float(original_min), float(original_max)),
        "clipped_range": (float(clipped_min), float(clipped_max)),
        "clip_bounds": (float(bounds[0]), float(bounds[1])),
    }
    
    return R_work, stats


def load_tensors_from_cache(
    cache_dir: str,
    config_hash: str | None = None,
) -> Optional[tuple]:
    """Load memory-mapped tensors from cache."""
    mp = os.path.join(cache_dir, "tensor_metadata.pkl")
    if not os.path.exists(mp):
        print("No cache metadata found.")
        return None
    try:
        with open(mp, "rb") as f:
            meta = pickle.load(f)
        if config_hash and meta.get("config_hash") != config_hash:
            print(f"Config hash mismatch: cached={meta.get('config_hash')}, current={config_hash}")
            return None

        rp = os.path.join(cache_dir, "defi_R_mmap.dat")
        vp = os.path.join(cache_dir, "defi_VOL_mmap.dat")
        fp = os.path.join(cache_dir, "defi_F_mmap.dat")
        wp = os.path.join(cache_dir, "defi_WIN_mmap.dat")
        xp = os.path.join(cache_dir, "defi_X_mmap.dat")
        if not (os.path.exists(rp) and os.path.exists(vp)):
            return None

        R = np.memmap(rp, dtype="float32", mode="r", shape=meta["R_shape"])
        V = np.memmap(vp, dtype="float32", mode="r", shape=meta["VOL_shape"])

        # State tensor: new compact format stores a feature panel (F) + per-sample
        # window-start index (WIN) and exposes a lazy WindowedX. Older caches that
        # predate this store the fully-expanded X array directly — support both.
        if os.path.exists(fp) and os.path.exists(wp) and "F_shape" in meta:
            F = np.memmap(fp, dtype="float32", mode="r", shape=meta["F_shape"])
            win = np.memmap(wp, dtype="int64", mode="r", shape=meta["WIN_shape"])
            X = WindowedX(F, np.asarray(win), meta["lookback"])
        elif os.path.exists(xp):
            X = np.memmap(xp, dtype="float32", mode="r", shape=meta["X_shape"])
        else:
            return None

        # Reattach per-sample pair ids from their own memmap (older caches may
        # predate this file; fall back to None so callers degrade gracefully).
        pid_path = os.path.join(cache_dir, "defi_PID_mmap.dat")
        pid_shape = meta.get("PID_shape", (meta["R_shape"][0],))
        if os.path.exists(pid_path):
            meta["PAIR_IDS"] = np.array(
                np.memmap(pid_path, dtype="int32", mode="r", shape=pid_shape)
            )
        else:
            meta["PAIR_IDS"] = None
            if "N_PAIRS" not in meta:
                print("⚠️  Cache predates pair-id support; rebuild tensors "
                      "(FORCE_REBUILD_TENSORS=True) to enable pair identity.")
        print(f"Loaded cached tensors: X={X.shape}")
        return X, R, V, meta
    except Exception as _:
        traceback.print_exc()
        return None


# ---------------------------------------------------------------------------
# Segments & embargo
# ---------------------------------------------------------------------------

def compute_segments(
    timestamps: pd.DatetimeIndex,
    freq: str,
) -> list[tuple[int, int]]:
    """
    Split a (sliced) sample-timestamp index into contiguous segments.

    Samples are stored pair-major then chronologically per interval, so the
    timestamp stream jumps (gap, or a reset to an earlier time on a new pair)
    at every (pair, interval) boundary. A boundary is any step that is not
    exactly one ``freq`` increment. Returns half-open ``(lo, hi)`` index ranges
    into ``timestamps`` — exactly the form ``StatArbEnv(episode_segments=...)``
    expects.
    """
    n = len(timestamps)
    if n == 0:
        return []
    step = pd.Timedelta(_normalize_pandas_freq_alias(freq))
    ts = pd.DatetimeIndex(timestamps)
    deltas = ts[1:] - ts[:-1]
    segments = []
    start = 0
    for i in range(1, n):
        d = deltas[i - 1]
        # Boundary on any gap, reset, or non-unit step.
        if not (pd.Timedelta(0) < d <= step):
            segments.append((start, i))
            start = i
    segments.append((start, n))
    return segments


def drop_outlier_segments(
    R: np.ndarray,
    segments: list[tuple[int, int]],
    threshold: float = 0.15,
) -> tuple[list[tuple[int, int]], int]:
    """Drop (pair, interval) segments containing a glitch-scale return bar.

    A segment ``(lo, hi)`` is removed when ``|R|`` on either leg exceeds
    ``threshold`` anywhere in ``R[lo:hi]`` (raw per-bar log return). This blocks
    data glitches — e.g. a pair-day where one leg swings tens of percent in a
    single bar — from ever being trained on or backtested, since a single such
    bar corrupts the whole episode's equity curve.

    Returns ``(kept_segments, n_dropped)``. ``threshold <= 0`` keeps everything.
    """
    if threshold is None or threshold <= 0 or not segments:
        return list(segments), 0
    R = np.asarray(R, dtype=float)
    absR = np.abs(R)
    kept, dropped = [], 0
    for lo, hi in segments:
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            continue
        window = absR[lo:hi]
        # nan-safe: a NaN is not a glitch bar by itself (the env zeroes it).
        if np.nanmax(window) > threshold if window.size else False:
            dropped += 1
            continue
        kept.append((lo, hi))
    return kept, dropped


def embargo_mask(
    timestamps: pd.DatetimeIndex,
    split_start: str | pd.Timestamp,
    lookback: int,
    freq: str,
) -> np.ndarray:
    """
    Boolean keep-mask that purges samples whose lookback window reaches before
    ``split_start``.

    This enforces the documented lookback-sized gap between splits: a sample is
    dropped when ``timestamp - lookback*freq`` falls before the split start, so
    no validation/test observation window overlaps the preceding split. With
    non-overlapping daily windows this drops nothing, but it keeps the splits
    clean for overlapping-window configurations.
    """
    if len(timestamps) == 0:
        return np.zeros(0, dtype=bool)
    ts = pd.DatetimeIndex(timestamps)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    elif ts.tz != pytz.UTC:
        ts = ts.tz_convert("UTC")
    start = pd.Timestamp(split_start)
    start = start.tz_localize("UTC") if start.tz is None else start.tz_convert("UTC")
    step = pd.Timedelta(_normalize_pandas_freq_alias(freq))
    window_start = ts - step * int(lookback)
    return np.asarray(window_start >= start)


# ---------------------------------------------------------------------------
# Slicing
# ---------------------------------------------------------------------------

def slice_by_mask(
    X: np.ndarray,
    R: np.ndarray,
    VOL: np.ndarray,
    timestamps: pd.DatetimeIndex,
    mask: np.ndarray,
    time_index: pd.DatetimeIndex | None = None,
    pair_ids: np.ndarray | None = None,
) -> tuple:
    """
    Slice tensors by a boolean mask on the panel time index.

    Returns ``(X, R, VOL, timestamps)``, or ``(X, R, VOL, timestamps, pair_ids)``
    when ``pair_ids`` is supplied.
    """
    ts = timestamps
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    elif ts.tz != pytz.UTC:
        ts = ts.tz_convert("UTC")

    if time_index is not None:
        mt = time_index[mask]
    else:
        mt = ts[mask] if len(mask) == len(ts) else ts

    if hasattr(mt, "tz") and mt.tz is None:
        mt = mt.tz_localize("UTC")
    elif hasattr(mt, "tz") and mt.tz != pytz.UTC:
        mt = mt.tz_convert("UTC")

    start, end = mt.min(), mt.max()
    sm = (ts >= start) & (ts <= end)
    idx = np.where(sm)[0]
    if len(idx) == 0:
        raise ValueError(f"No data in [{start}, {end}]")
    print(f"Slicing: {len(idx)} samples in [{start}, {end}]")
    if pair_ids is not None:
        return X[idx], R[idx], VOL[idx], ts[idx], np.asarray(pair_ids)[idx]
    return X[idx], R[idx], VOL[idx], ts[idx]
