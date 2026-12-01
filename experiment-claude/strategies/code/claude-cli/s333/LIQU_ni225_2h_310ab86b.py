import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "ma_len": (10, 60, "int"),
    "k_atr": (1.0, 3.5, "float"),
    "k_salida": (0.0, 2.0, "float"),
    "hold_max": (3, 40, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, atr_len, ma_len, k_atr, k_salida, hold_max):
    close = df["close"]

    atr = _atr(df, atr_len)
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    dist_atr = (close - ma) / atr

    entry_threshold = ma - k_atr * atr
    exit_threshold = ma - k_salida * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["dist_atr"] = dist_atr
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold
    return out


def generate_signals(df, atr_len, ma_len, k_atr, k_salida, hold_max):
    ind = indicators(df, atr_len, ma_len, k_atr, k_salida, hold_max)

    close = df["close"]
    open_ = df["open"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = ind["atr"].notna() & ind["ma"].notna()

    oversold = valid & (close < ind["entry_threshold"]) & (close < open_)
    reabsorbed = valid & (close > ind["exit_threshold"])

    n = len(df)
    in_position = False
    bars_held = 0

    close_vals = close.to_numpy()
    oversold_vals = oversold.to_numpy()
    reabsorbed_vals = reabsorbed.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if reabsorbed_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
        else:
            if oversold_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits