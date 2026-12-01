import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 150, "int"),
    "er_n": (10, 60, "int"),
    "er_min": (0.2, 0.6, "float"),
    "atr_pct": (60.0, 95.0, "float"),
    "k_stop": (1.5, 5.0, "float"),
}


def indicators(df, ma_n, er_n, er_min, atr_pct, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    net_change = (close - close.shift(er_n)).abs()
    diffs = close.diff().abs()
    gross_change = diffs.rolling(er_n, min_periods=er_n).sum()
    er = net_change / gross_change.replace(0.0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    atr_threshold = atr.rolling(250, min_periods=250).quantile(atr_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["er"] = er
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    out["close_above_ma"] = close > ma
    return out


def generate_signals(df, ma_n, er_n, er_min, atr_pct, k_stop):
    close = df["close"]
    ind = indicators(df, ma_n, er_n, er_min, atr_pct, k_stop)

    ma = ind["ma"]
    er = ind["er"]
    atr = ind["atr"]
    atr_threshold = ind["atr_threshold"]

    above_ma_now = close > ma
    above_ma_prev = above_ma_now.shift(1)

    entries = (
        above_ma_now
        & above_ma_prev.fillna(False)
        & (er > er_min)
        & (atr < atr_threshold)
    )
    entries = entries.fillna(False)

    below_ma = (close < ma).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    below_ma_arr = below_ma.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_close = close_arr[i]
                entry_atr = atr_arr[i]
        else:
            stop_level = entry_close - k_stop * entry_atr
            ma_exit = below_ma_arr[i]
            stop_exit = (
                not np.isnan(stop_level) and close_arr[i] < stop_level
            )
            if ma_exit or stop_exit:
                exits_arr[i] = True
                in_position = False
                entry_close = np.nan
                entry_atr = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits