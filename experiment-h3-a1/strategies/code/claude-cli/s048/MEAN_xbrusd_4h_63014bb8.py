import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "atr_n": (7, 25, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "vol_win": (10, 40, "int"),
    "max_hold": (5, 20, "int"),
}


def indicators(df, ma_n, atr_n, k_atr, vol_win, max_hold):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    lower_band = ma - k_atr * atr

    vol_ma = volume.rolling(vol_win).mean()

    bearish = close < open_
    bearish_streak = (
        bearish.astype(int)
        .rolling(3)
        .sum()
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["vol_ma"] = vol_ma
    out["bearish_streak"] = bearish_streak
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, ma_n, atr_n, k_atr, vol_win, max_hold):
    ind = indicators(df, ma_n, atr_n, k_atr, vol_win, max_hold)

    three_bearish = ind["bearish_streak"] >= 3
    below_band = ind["close"] < ind["lower_band"]
    vol_contraction = ind["volume"] < ind["vol_ma"]

    raw_entry = three_bearish & below_band & vol_contraction
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    close_above_ma = ind["close"] > ind["ma"]

    entries_vals = entries.values
    close_above_vals = close_above_ma.values
    n = len(df)
    exits = np.zeros(n, dtype=bool)

    bars_in_trade = -1
    in_position = False
    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_above_vals[i] or bars_in_trade >= max_hold:
                exits[i] = True
                in_position = False
        if entries_vals[i] and not in_position:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits