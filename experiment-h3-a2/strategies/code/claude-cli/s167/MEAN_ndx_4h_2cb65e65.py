import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "trend_ma": (50, 250, "int"),
    "max_hold": (3, 30, "int"),
}


def indicators(df, ma_n, atr_n, k_atr, trend_ma, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_n).mean()
    trend = close.rolling(trend_ma).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    lower_band = ma - k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["trend"] = trend
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["close"] = close
    return out


def generate_signals(df, ma_n, atr_n, k_atr, trend_ma, max_hold):
    ind = indicators(df, ma_n, atr_n, k_atr, trend_ma, max_hold)

    close = df["close"]
    ma = ind["ma"]
    trend = ind["trend"]
    lower_band = ind["lower_band"]

    below_band = close < lower_band
    trend_intact = ma > trend

    condition = below_band & trend_intact
    prev_condition = condition.shift(1).fillna(False)

    entries = condition & (~prev_condition)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    ma_vals = ma.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(ma_vals[i])) and (close_vals[i] >= ma_vals[i])
            timed_out = bars_held >= max_hold
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i

    return entries, exits