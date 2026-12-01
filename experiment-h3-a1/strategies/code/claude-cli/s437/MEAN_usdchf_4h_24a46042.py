import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 250, "int"),
    "k": (0.5, 3.5, "float"),
    "atr_win": (5, 40, "int"),
    "max_hold": (5, 90, "int"),
}


def _atr(df, atr_win):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(span=atr_win, adjust=False, min_periods=atr_win).mean()
    return atr


def indicators(df, n, k, atr_win, max_hold):
    close = df["close"]
    ema = close.ewm(span=n, adjust=False, min_periods=n).mean()
    atr = _atr(df, atr_win)
    lower_band = ema - k * atr
    distance = close - lower_band

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["distance_to_band"] = distance
    return out


def generate_signals(df, n, k, atr_win, max_hold):
    close = df["close"]
    ind = indicators(df, n, k, atr_win, max_hold)
    ema = ind["ema"]
    lower_band = ind["lower_band"]

    below_band = close < lower_band
    valid = ema.notna() & lower_band.notna()
    below_band = below_band & valid

    prev_below = below_band.shift(1).fillna(False)
    entries = below_band & (~prev_below)

    at_or_above_ema = (close >= ema) & valid

    n_bars = len(df)
    entries_arr = entries.to_numpy()
    exit_cond_arr = at_or_above_ema.to_numpy()
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n_bars):
        if in_position:
            held = i - entry_idx
            if exit_cond_arr[i] or held >= max_hold:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits