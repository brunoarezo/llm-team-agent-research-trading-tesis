import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "look_back": (40, 150, "int"),
    "pct_low": (10.0, 40.0, "float"),
    "ma_long": (30, 150, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, atr_n, look_back, pct_low, ma_long, max_hold):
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

    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()

    atr_pct_low = atr.rolling(look_back, min_periods=look_back).quantile(pct_low / 100.0)
    atr_pct_high = atr.rolling(look_back, min_periods=look_back).quantile(0.80)

    ma = close.rolling(ma_long, min_periods=ma_long).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_low"] = atr_pct_low
    out["atr_pct_high"] = atr_pct_high
    out["ma_long"] = ma
    out["above_ma"] = close > ma
    out["vol_compressed"] = atr < atr_pct_low
    out["vol_expanded"] = atr > atr_pct_high
    return out


def generate_signals(df, atr_n, look_back, pct_low, ma_long, max_hold):
    ind = indicators(df, atr_n, look_back, pct_low, ma_long, max_hold)
    close = df["close"]

    entries = ind["vol_compressed"] & ind["above_ma"]
    entries = entries.fillna(False)

    below_ma_exit = close < ind["ma_long"]
    vol_expand_exit = ind["vol_expanded"]

    exits_raw = (below_ma_exit | vol_expand_exit).fillna(False)

    entries_arr = entries.to_numpy()
    exits_raw_arr = exits_raw.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exits_raw_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits