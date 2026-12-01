import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "v": (1.2, 3.0, "float"),
    "n_reg": (500, 2500, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ma, k_desv, v, n_reg, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n_ma).mean()

    ret = close.pct_change()
    sd = ret.rolling(n_ma).std()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_ma).mean()

    ma_long = close.rolling(n_reg).mean()

    lower_band = ma * (1 - k_desv * sd)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["tr"] = tr
    out["atr"] = atr
    out["ma_long"] = ma_long
    out["lower_band"] = lower_band

    return out


def generate_signals(df, n_ma, k_desv, v, n_reg, hold_max):
    ind = indicators(df, n_ma, k_desv, v, n_reg, hold_max)
    close = df["close"]

    cond_desv = close < ind["lower_band"]
    cond_expansion = ind["tr"] > (v * ind["atr"])
    cond_regime = close > ind["ma_long"]

    raw_entry = cond_desv & cond_expansion & cond_regime
    raw_entry = raw_entry.fillna(False)

    cross_up = (close > ind["ma"]) & (close.shift(1) <= ind["ma"].shift(1))
    cross_up = cross_up.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = raw_entry.values
    cross_vals = cross_up.values
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if cross_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits