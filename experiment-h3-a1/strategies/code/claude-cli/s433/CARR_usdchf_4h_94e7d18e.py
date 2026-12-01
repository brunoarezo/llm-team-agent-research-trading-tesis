import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (10, 120, "int"),
    "vol_pct": (20, 60, "int"),
    "exit_vol_pct": (65, 98, "int"),
    "hold_bars": (6, 80, "int"),
    "ma_len": (20, 220, "int"),
}


def indicators(df, vol_lookback, vol_pct, exit_vol_pct, hold_bars, ma_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_lookback).std()

    # Percentil expansivo (solo informacion ya conocida) sobre ventana de 2 anios
    # (asumiendo barras de 4h: 6 barras/dia * 365 dias * 2 anios)
    bars_per_day = 6
    expanding_window = bars_per_day * 365 * 2

    min_periods = max(vol_lookback * 2, 60)

    def rolling_rank_pct(series, window, minp):
        def rank_last(x):
            if len(x) < 2 or np.isnan(x[-1]):
                return np.nan
            valid = x[~np.isnan(x)]
            if len(valid) < 2:
                return np.nan
            last = valid[-1]
            return 100.0 * (valid <= last).sum() / len(valid)
        return series.rolling(window, min_periods=minp).apply(rank_last, raw=True)

    vol_rank = rolling_rank_pct(realized_vol, expanding_window, min_periods)

    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["ma"] = ma
    out["close_above_ma"] = (close > ma).astype(float)
    return out


def generate_signals(df, vol_lookback, vol_pct, exit_vol_pct, hold_bars, ma_len):
    ind = indicators(df, vol_lookback, vol_pct, exit_vol_pct, hold_bars, ma_len)
    close = df["close"]

    vol_rank = ind["vol_rank"]
    ma = ind["ma"]

    valid = vol_rank.notna() & ma.notna()

    entry_cond = (vol_rank < vol_pct) & (close > ma) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    vol_rank_arr = vol_rank.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            vol_too_high = (not np.isnan(vol_rank_arr[i])) and (vol_rank_arr[i] > exit_vol_pct)
            below_ma = (not np.isnan(ma_arr[i])) and (close_arr[i] < ma_arr[i])
            time_exit = bars_since_entry >= hold_bars

            if vol_too_high or below_ma or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits