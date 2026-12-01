import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (50, 400, "int"),
    "gap_z": (0.3, 2.5, "float"),
    "h_bars": (1, 8, "int"),
    "max_hold": (6, 72, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}

# Calendar constant, not a free strategy parameter: hourly bars separated by
# more than this many hours imply a weekend/holiday closure just happened.
_WEEK_GAP_HOURS = 3.0


def _core(df, n_vol, gap_z, h_bars, max_hold, stop_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- detect the weekly reopen bar directly from the timestamp gap ---
    hours_since_prev = df.index.to_series().diff().dt.total_seconds() / 3600.0
    is_week_open = (hours_since_prev > _WEEK_GAP_HOURS).fillna(False)

    # --- volatility measured strictly up to the last bar before the gap ---
    log_close = np.log(close)
    ret = log_close.diff()
    vol = ret.rolling(n_vol).std()
    vol_prev = vol.shift(1)

    # --- weekend gap, in log terms, normalized by pre-gap volatility ---
    gap_log = np.log(open_) - log_close.shift(1)
    gap_norm = gap_log / vol_prev.replace(0.0, np.nan)

    # --- true range / ATR used for the stop distance ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    # --- bring reopen-bar quantities forward to the entry bar (h_bars later) ---
    is_entry_bar = is_week_open.shift(h_bars).fillna(False).astype(bool)
    gap_norm_entry = gap_norm.shift(h_bars)
    reopen_open_entry = open_.shift(h_bars)
    friday_close_entry = close.shift(h_bars + 1)

    # --- fraction of the post-reopen drop already recovered by the entry bar ---
    min_low_since_open = low.rolling(h_bars + 1).min()
    drop_range = reopen_open_entry - min_low_since_open
    recovered_frac = np.where(
        drop_range > 1e-12,
        (close - min_low_since_open) / drop_range,
        1.0,
    )
    recovered_frac = pd.Series(recovered_frac, index=df.index)

    return {
        "is_week_open": is_week_open,
        "gap_norm": gap_norm,
        "vol_prev": vol_prev,
        "atr": atr,
        "is_entry_bar": is_entry_bar,
        "gap_norm_entry": gap_norm_entry,
        "friday_close_entry": friday_close_entry,
        "min_low_since_open": min_low_since_open,
        "recovered_frac": recovered_frac,
    }


def indicators(df, n_vol, gap_z, h_bars, max_hold, stop_atr):
    c = _core(df, n_vol, gap_z, h_bars, max_hold, stop_atr)
    out = pd.DataFrame(index=df.index)
    out["is_week_open"] = c["is_week_open"].astype(float)
    out["gap_norm"] = c["gap_norm"]
    out["vol_prev"] = c["vol_prev"]
    out["atr"] = c["atr"]
    out["recovered_frac"] = c["recovered_frac"]
    out["min_low_since_open"] = c["min_low_since_open"]
    return out


def generate_signals(df, n_vol, gap_z, h_bars, max_hold, stop_atr):
    c = _core(df, n_vol, gap_z, h_bars, max_hold, stop_atr)

    condition_gap = c["gap_norm_entry"] < -gap_z
    condition_recovery = c["recovered_frac"] >= (1.0 / 3.0)

    entries = (c["is_entry_bar"] & condition_gap & condition_recovery)
    entries = entries.fillna(False).astype(bool)

    close = df["close"]
    low = df["low"]
    atr = c["atr"]
    friday_close_entry = c["friday_close_entry"]

    n = len(df)
    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    target_vals = friday_close_entry.values

    exits = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.values)

    for i in entry_positions:
        a = atr_vals[i]
        target = target_vals[i]
        entry_price = close_vals[i]
        if not np.isfinite(a) or not np.isfinite(target):
            continue
        stop_price = entry_price - stop_atr * a
        last = min(i + max_hold, n - 1)
        exit_i = last
        for j in range(i + 1, last + 1):
            if close_vals[j] >= target or low_vals[j] <= stop_price:
                exit_i = j
                break
        exits[exit_i] = True

    exits = pd.Series(exits, index=df.index)
    return entries, exits