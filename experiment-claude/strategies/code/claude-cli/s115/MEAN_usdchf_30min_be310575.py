import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "ma_n": (10, 100, "int"),
    "hold_max": (2, 20, "int"),
    "range_frac": (0.1, 0.5, "float"),
}


def indicators(df, atr_n, k_entrada, ma_n, hold_max, range_frac):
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
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    two_bar_price_change = close - close.shift(2)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    ref_level = (close + close.shift(1)) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["two_bar_price_change"] = two_bar_price_change
    out["entry_threshold"] = -k_entrada * atr
    out["close_position"] = close_position
    out["ma"] = ma
    out["ref_level"] = ref_level
    return out


def generate_signals(df, atr_n, k_entrada, ma_n, hold_max, range_frac):
    ind = indicators(df, atr_n, k_entrada, ma_n, hold_max, range_frac)
    close = df["close"]

    cond_drop = ind["two_bar_price_change"] < ind["entry_threshold"]
    cond_pos = ind["close_position"] < range_frac
    cond_ma = close < ind["ma"]

    raw_entry = (cond_drop & cond_pos & cond_ma).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_values = raw_entry.values
    ref_values = ind["ref_level"].values
    close_values = close.values

    in_position = False
    entry_bar = -1
    ref_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_values[i]:
                entries.iloc[i] = True
                in_position = True
                entry_bar = i
                ref_level = ref_values[i]
        else:
            bars_held = i - entry_bar
            if close_values[i] > ref_level or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_bar = -1
                ref_level = np.nan

    return entries, exits