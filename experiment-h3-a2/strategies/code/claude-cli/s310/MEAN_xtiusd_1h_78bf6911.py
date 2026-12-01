import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "k_band": (1.0, 4.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_ma, n_atr, k_band, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    lower_band = ma - k_band * atr
    ret_3 = close.pct_change(3)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["ret_3"] = ret_3
    return out


def generate_signals(df, n_ma, n_atr, k_band, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, n_atr, k_band, hold_max)

    below_band = close < ind["lower_band"]
    neg_ret = ind["ret_3"] < 0

    raw_entry = (below_band & neg_ret).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    ma_vals = ind["ma"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            ma_i = ma_vals[i]
            above_ma = (not np.isnan(ma_i)) and (close_vals[i] > ma_i)
            if above_ma or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits