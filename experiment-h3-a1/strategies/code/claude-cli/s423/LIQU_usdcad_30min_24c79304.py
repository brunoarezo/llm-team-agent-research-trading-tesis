import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "vol_q": (0.1, 0.5, "float"),
    "atr_len": (7, 60, "int"),
    "ma_len": (10, 100, "int"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, drop_atr, vol_q, atr_len, ma_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_frac = atr / close

    ret_2b = close.pct_change(2)

    vol_2b = volume.rolling(2, min_periods=2).sum()
    vol_rank = vol_2b.rolling(500, min_periods=50).apply(
        lambda s: (s < s.iloc[-1]).mean(), raw=False
    )

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_frac"] = atr_frac
    out["ret_2b"] = ret_2b
    out["vol_2b"] = vol_2b
    out["vol_rank"] = vol_rank
    out["ma"] = ma
    out["drop_threshold"] = -drop_atr * atr_frac
    return out


def generate_signals(df, drop_atr, vol_q, atr_len, ma_len, hold_bars):
    ind = indicators(df, drop_atr, vol_q, atr_len, ma_len, hold_bars)
    close = df["close"]

    cond_drop = ind["ret_2b"] < ind["drop_threshold"]
    cond_thin = ind["vol_rank"] < vol_q

    entries = (cond_drop & cond_thin).fillna(False)

    above_ma = close > ind["ma"]

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    above_ma_arr = above_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if above_ma_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits