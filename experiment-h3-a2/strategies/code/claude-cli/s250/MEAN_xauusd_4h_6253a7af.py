import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (50, 250, "int"),
    "look_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "atr_k": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_long, look_n, atr_n, atr_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_long, min_periods=ma_long).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rolling_max_close = close.rolling(look_n, min_periods=look_n).max()
    prev_rolling_max_close = rolling_max_close.shift(1)

    drawdown = prev_rolling_max_close - close
    drawdown_atr = drawdown / atr

    uptrend = close > ma
    stabilizing = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["rolling_max_close"] = rolling_max_close
    out["prev_rolling_max_close"] = prev_rolling_max_close
    out["drawdown_atr"] = drawdown_atr
    out["uptrend"] = uptrend
    out["stabilizing"] = stabilizing
    out["threshold"] = atr_k
    return out


def generate_signals(df, ma_long, look_n, atr_n, atr_k, hold_max):
    close = df["close"]
    ind = indicators(df, ma_long, look_n, atr_n, atr_k, hold_max)

    valid = ind["ma"].notna() & ind["atr"].notna() & ind["prev_rolling_max_close"].notna()

    entry_cond = (
        ind["uptrend"]
        & (ind["drawdown_atr"] >= atr_k)
        & ind["stabilizing"]
        & valid
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    entry_cond_vals = entry_cond.values
    ref_max_vals = ind["prev_rolling_max_close"].values

    in_position = False
    bars_in_position = 0
    entry_ref_max = np.nan

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if close_vals[i] > entry_ref_max or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
                entry_ref_max = np.nan
            continue

        if entry_cond_vals[i]:
            entries[i] = True
            in_position = True
            bars_in_position = 0
            entry_ref_max = ref_max_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits