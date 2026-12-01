import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "stop_k": (0.5, 3.0, "float"),
    "hold_max": (3, 48, "int"),
    "lower_third": (0.15, 0.5, "float"),
}


def indicators(df, atr_n, k, stop_k, hold_max, lower_third):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    drop_norm = (close - open_) / atr.replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop_norm"] = drop_norm
    out["close_pos"] = close_pos
    out["bar_range"] = bar_range
    return out


def generate_signals(df, atr_n, k, stop_k, hold_max, lower_third):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, k, stop_k, hold_max, lower_third)
    atr = ind["atr"]
    drop_norm = ind["drop_norm"]
    close_pos = ind["close_pos"]

    entry_cond = (drop_norm < -k) & (close_pos < lower_third)
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    stop_level = np.nan
    bars_held = 0

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                a = atr_vals[i]
                if np.isnan(a):
                    a = 0.0
                stop_level = low_vals[i] - stop_k * a
                bars_held = 0
        else:
            bars_held += 1
            do_exit = False
            if close_vals[i] > entry_high:
                do_exit = True
            elif bars_held >= hold_max:
                do_exit = True
            elif close_vals[i] < stop_level:
                do_exit = True

            if do_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                stop_level = np.nan
                bars_held = 0

    return entries, exits