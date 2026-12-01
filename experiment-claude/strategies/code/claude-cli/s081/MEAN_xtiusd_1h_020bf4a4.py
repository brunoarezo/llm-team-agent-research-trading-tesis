import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "k_stop": (1.5, 4.5, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, n_ma, k_entry, k_stop, hold_max):
    close = df["close"]

    banda = close.rolling(window=n_ma, min_periods=n_ma).mean()
    ancho = close.rolling(window=n_ma, min_periods=n_ma).std(ddof=0)
    banda_inf_entry = banda - k_entry * ancho
    banda_inf_stop = banda - k_stop * ancho

    out = pd.DataFrame(index=df.index)
    out["banda"] = banda
    out["ancho"] = ancho
    out["banda_inf_entry"] = banda_inf_entry
    out["banda_inf_stop"] = banda_inf_stop
    return out


def generate_signals(df, n_ma, k_entry, k_stop, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_ma, k_entry, k_stop, hold_max)
    banda = ind["banda"]
    banda_inf_entry = ind["banda_inf_entry"]
    banda_inf_stop = ind["banda_inf_stop"]

    low_prev = low.shift(1)

    entry_cond = (
        (close <= banda_inf_entry)
        & (low > low_prev)
        & banda.notna()
        & banda_inf_entry.notna()
        & low_prev.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    banda_vals = banda.values
    stop_vals = banda_inf_stop.values
    entry_vals = entry_cond.values

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            reached_mean = (not np.isnan(banda_vals[i])) and close_vals[i] >= banda_vals[i]
            hit_stop = (not np.isnan(stop_vals[i])) and close_vals[i] < stop_vals[i]
            timed_out = bars_held >= hold_max
            if reached_mean or hit_stop or timed_out:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits