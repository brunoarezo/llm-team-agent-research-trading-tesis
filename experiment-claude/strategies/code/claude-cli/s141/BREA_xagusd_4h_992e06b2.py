import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 15, "int"),
    "comp_th": (0.3, 0.8, "float"),
    "exp_th": (1.0, 2.5, "float"),
    "n_breakout": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_corto, comp_th, exp_th, n_breakout, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    n_largo = max(int(n_corto * 4), n_corto + 5)

    atr_short = tr.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_long = tr.rolling(window=n_largo, min_periods=n_largo).mean()
    vol_ratio = atr_short / atr_long
    vol_ratio_prev = vol_ratio.shift(1)

    breakout_level = close.shift(1).rolling(window=n_breakout, min_periods=n_breakout).max()
    sma_exit = close.rolling(window=n_breakout, min_periods=n_breakout).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["vol_ratio"] = vol_ratio
    out["vol_ratio_prev"] = vol_ratio_prev
    out["breakout_level"] = breakout_level
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, n_corto, comp_th, exp_th, n_breakout, hold_max):
    ind = indicators(df, n_corto, comp_th, exp_th, n_breakout, hold_max)
    close = df["close"]

    compression_prev = (ind["vol_ratio_prev"] < comp_th).fillna(False)
    breakout = (close > ind["breakout_level"]).fillna(False)
    entry_raw = (compression_prev & breakout).to_numpy()

    exit_expansion = (ind["vol_ratio"] > exp_th).fillna(False)
    exit_ma = (close < ind["sma_exit"]).fillna(False)
    exit_rule = (exit_expansion | exit_ma).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_rule[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s