import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (30, 100, "int"),
    "p_bajo": (5.0, 30.0, "float"),
    "n_caida": (2, 8, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_rango, p_bajo, n_caida, hold_max):
    close = df["close"]

    roll_low = close.rolling(n_rango, min_periods=n_rango).quantile(p_bajo / 100.0)
    roll_median = close.rolling(n_rango, min_periods=n_rango).median()
    caida_acum = close.pct_change(n_caida)

    out = pd.DataFrame(index=df.index)
    out["roll_low"] = roll_low
    out["roll_median"] = roll_median
    out["caida_acum"] = caida_acum
    return out


def generate_signals(df, n_rango, p_bajo, n_caida, hold_max):
    close = df["close"]
    ind = indicators(df, n_rango, p_bajo, n_caida, hold_max)

    cond_banda_baja = close < ind["roll_low"]
    cond_caida = ind["caida_acum"] < 0.0

    raw_entry = (cond_banda_baja & cond_caida).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    median_vals = ind["roll_median"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            median_i = median_vals[i]
            recovered = (not np.isnan(median_i)) and (close_vals[i] >= median_i)
            timed_out = bars_in_pos >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits