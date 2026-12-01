import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_trend": (15, 150, "int"),
    "n_fast": (4, 25, "int"),
    "er_len": (6, 60, "int"),
    "er_thr": (0.15, 0.65, "float"),
    "hold_bars": (5, 70, "int"),
}


def indicators(df, n_trend, n_fast, er_len, er_thr, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()
    sma_fast = close.rolling(n_fast, min_periods=n_fast).mean()

    net_change = (close - close.shift(er_len)).abs()
    path_sum = close.diff().abs().rolling(er_len, min_periods=er_len).sum()

    er = net_change / path_sum.replace(0.0, np.nan)
    er = er.clip(upper=1.0)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_fast"] = sma_fast
    out["efficiency_ratio"] = er
    out["er_threshold"] = er_thr
    out["er_exit_threshold"] = er_thr / 2.0
    return out


def generate_signals(df, n_trend, n_fast, er_len, er_thr, hold_bars):
    close = df["close"]
    ind = indicators(df, n_trend, n_fast, er_len, er_thr, hold_bars)

    sma_trend = ind["sma_trend"]
    sma_fast = ind["sma_fast"]
    er = ind["efficiency_ratio"]

    trend_ok = close > sma_trend
    er_ok = er > er_thr
    valid = sma_trend.notna() & sma_fast.notna() & er.notna()

    raw_entry = trend_ok & er_ok & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    sma_fast_arr = sma_fast.to_numpy()
    er_arr = er.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    er_exit_thr = er_thr / 2.0

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                in_position = True
                entry_idx = i
                entries[i] = True
        else:
            bars_held = i - entry_idx
            sma_fast_exit = (not np.isnan(sma_fast_arr[i])) and (close_arr[i] < sma_fast_arr[i])
            er_exit = (not np.isnan(er_arr[i])) and (er_arr[i] < er_exit_thr)
            time_exit = bars_held >= hold_bars

            if sma_fast_exit or er_exit or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits