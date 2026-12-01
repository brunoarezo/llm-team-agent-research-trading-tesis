import pandas as pd
import numpy as np

PARAM_SPACE = {
    "seq_n": (2, 6, "int"),
    "atr_n": (5, 40, "int"),
    "rango_mult": (0.4, 1.2, "float"),
    "stop_mult": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, seq_n, atr_n, rango_mult, stop_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_range = high - low
    avg_range = bar_range.rolling(atr_n).mean()

    # número de cierres consecutivos descendentes hasta la barra actual (incluida)
    down = (close < close.shift(1)).astype(int)
    # reinicia el contador cada vez que down es 0
    grp = (down == 0).cumsum()
    down_streak = down.groupby(grp).cumsum()

    range_ratio = bar_range / avg_range
    close_pos_in_range = (close - low) / bar_range.replace(0, np.nan)

    # máximo de las seq_n barras PREVIAS a la barra actual (sin incluirla)
    prior_high = high.shift(1).rolling(seq_n).max()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["down_streak"] = down_streak
    out["close_pos_in_range"] = close_pos_in_range
    out["prior_high"] = prior_high
    out["signal_low"] = low
    return out


def generate_signals(df, seq_n, atr_n, rango_mult, stop_mult, hold_max):
    ind = indicators(df, seq_n, atr_n, rango_mult, rango_mult and stop_mult, hold_max) if False else indicators(df, seq_n, atr_n, rango_mult, stop_mult, hold_max)

    close = df["close"]
    n = len(df)

    seq_ok = ind["down_streak"] >= seq_n
    range_ok = ind["range_ratio"] < rango_mult
    rejection_ok = ind["close_pos_in_range"] > 0.20

    setup = (seq_ok & range_ok & rejection_ok).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    prior_high_arr = ind["prior_high"].to_numpy()
    signal_low_arr = ind["signal_low"].to_numpy()
    avg_range_arr = ind["avg_range"].to_numpy()
    setup_arr = setup.to_numpy()

    in_position = False
    entry_idx = -1
    target = np.nan
    stop_level = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > target
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target = np.nan
                stop_level = np.nan
            continue

        if setup_arr[i]:
            ph = prior_high_arr[i]
            sl = signal_low_arr[i]
            ar = avg_range_arr[i]
            if np.isnan(ph) or np.isnan(ar):
                continue
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            target = ph
            stop_level = sl - stop_mult * ar

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits