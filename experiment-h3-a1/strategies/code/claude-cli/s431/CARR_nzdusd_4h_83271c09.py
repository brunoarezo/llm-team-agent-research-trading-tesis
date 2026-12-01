import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 150, "int"),
    "vol_rank_window": (150, 1200, "int"),
    "vol_pct_max": (10, 60, "float"),
    "ma_len": (20, 250, "int"),
    "hold_bars": (4, 60, "int"),
}


def indicators(df, vol_lookback, vol_rank_window, vol_pct_max, ma_len, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_lookback).std()

    vol_rank_window_int = int(vol_rank_window)
    min_periods = max(2, vol_rank_window_int // 5)

    def pct_rank(window):
        if np.isnan(window[-1]):
            return np.nan
        valid = window[~np.isnan(window)]
        if valid.size < 2:
            return np.nan
        last = valid[-1]
        return 100.0 * (valid < last).sum() / (valid.size - 1) if valid.size > 1 else np.nan

    vol_pctile = realized_vol.rolling(vol_rank_window_int, min_periods=min_periods).apply(
        pct_rank, raw=True
    )

    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_pctile"] = vol_pctile
    out["ma"] = ma
    out["close_above_ma"] = close > ma
    return out


def generate_signals(df, vol_lookback, vol_rank_window, vol_pct_max, ma_len, hold_bars):
    ind = indicators(df, vol_lookback, vol_rank_window, vol_pct_max, ma_len, hold_bars)
    close = df["close"]

    vol_pctile = ind["vol_pctile"]
    ma = ind["ma"]

    vol_high_threshold = 100.0 - vol_pct_max

    entry_cond = (vol_pctile < vol_pct_max) & (close > ma) & vol_pctile.notna() & ma.notna()
    exit_cond_signal = (vol_pctile > vol_high_threshold) | (close < ma)
    exit_cond_signal = exit_cond_signal & vol_pctile.notna() & ma.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = entry_cond.values
    exit_vals = exit_cond_signal.values
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_vals[i] or bars_in_position >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits