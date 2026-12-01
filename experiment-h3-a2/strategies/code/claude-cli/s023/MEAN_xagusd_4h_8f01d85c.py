import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (30, 120, "int"),
    "p_bajo": (0.05, 0.30, "float"),
    "p_alto": (0.40, 0.75, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_rango, p_bajo, p_alto, hold_max):
    roll_min = df["low"].rolling(n_rango, min_periods=n_rango).min()
    roll_max = df["high"].rolling(n_rango, min_periods=n_rango).max()
    denom = (roll_max - roll_min).replace(0, np.nan)
    pct_rango = (df["close"] - roll_min) / denom

    out = pd.DataFrame(index=df.index)
    out["roll_min"] = roll_min
    out["roll_max"] = roll_max
    out["pct_rango"] = pct_rango
    return out


def generate_signals(df, n_rango, p_bajo, p_alto, hold_max):
    ind = indicators(df, n_rango, p_bajo, p_alto, hold_max)
    pct_rango = ind["pct_rango"]
    prev_pct = pct_rango.shift(1)

    estabiliza = df["close"] > df["open"]
    entry_signal = (
        (prev_pct < p_bajo)
        & estabiliza
        & prev_pct.notna()
        & pct_rango.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    pct_vals = pct_rango.values
    entry_sig_vals = entry_signal.values

    in_position = False
    entry_idx = -1

    for t in range(n):
        if not in_position:
            if entry_sig_vals[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
        else:
            bars_held = t - entry_idx
            pv = pct_vals[t]
            if (not np.isnan(pv) and pv >= p_alto) or bars_held >= hold_max:
                exits[t] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits