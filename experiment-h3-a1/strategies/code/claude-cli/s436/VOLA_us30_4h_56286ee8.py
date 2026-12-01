import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 40, "int"),
    "drop_atr": (1.0, 4.0, "float"),
    "high_window": (5, 50, "int"),
    "ma_filter": (50, 400, "int"),
    "max_hold_bars": (3, 40, "int"),
}


def indicators(df, atr_window, drop_atr, high_window, ma_filter, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_window, min_periods=atr_window).mean()
    highest_high = high.rolling(window=high_window, min_periods=high_window).max()
    ma = close.rolling(window=ma_filter, min_periods=ma_filter).mean()
    threshold = highest_high - drop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["highest_high"] = highest_high
    out["ma"] = ma
    out["threshold"] = threshold
    # max_hold_bars no participa del cálculo continuo (es puramente temporal de salida),
    # se declara para mantener la firma consistente con PARAM_SPACE.
    out["max_hold_bars"] = max_hold_bars
    return out


def generate_signals(df, atr_window, drop_atr, high_window, ma_filter, max_hold_bars):
    ind = indicators(df, atr_window, drop_atr, high_window, ma_filter, max_hold_bars)

    close = df["close"]
    prev_close = close.shift(1)

    highest_high = ind["highest_high"]
    ma = ind["ma"]
    threshold = ind["threshold"]

    raw_entry = (close <= threshold) & (close > ma) & (close > prev_close)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    highest_vals = highest_high.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            hh = highest_vals[i]
            m = ma_vals[i]

            cond_recovery = (not np.isnan(hh)) and (close_vals[i] >= hh)
            cond_time = bars_held >= max_hold_bars
            cond_invalid = (not np.isnan(m)) and (close_vals[i] < m)

            if cond_recovery or cond_time or cond_invalid:
                exits.iloc[i] = True
                in_position = False

    return entries, exits