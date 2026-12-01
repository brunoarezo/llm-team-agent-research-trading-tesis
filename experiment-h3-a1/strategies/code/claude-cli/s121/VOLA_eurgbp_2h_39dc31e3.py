import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_bars": (4, 20, "int"),
    "atr_n": (10, 60, "int"),
    "exp_mult": (1.1, 2.5, "float"),
    "drift_max": (0.1, 0.6, "float"),
    "max_hold": (2, 20, "int"),
}


def indicators(df, n_bars, atr_n, exp_mult, drift_max, max_hold):
    n_bars = int(n_bars)
    atr_n = int(atr_n)
    max_hold = int(max_hold)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(window=n_bars, min_periods=n_bars).max()
    roll_min = low.rolling(window=n_bars, min_periods=n_bars).min()

    R = roll_max - roll_min
    D = (close - close.shift(n_bars)).abs()

    # Media de R de las ventanas anteriores (excluyendo la actual, para no
    # comparar R contra sí mismo dentro de su propia media).
    R_prev = R.shift(1)
    R_mean = R_prev.rolling(window=atr_n, min_periods=atr_n).mean()

    drift_ratio = D / R.replace(0.0, np.nan)
    mid_range = roll_min + R / 2.0

    expansion_ratio = R / R_mean.replace(0.0, np.nan)
    lower_half = close < mid_range

    out = pd.DataFrame(index=df.index)
    out["range_R"] = R
    out["drift_D"] = D
    out["R_mean"] = R_mean
    out["expansion_ratio"] = expansion_ratio
    out["drift_ratio"] = drift_ratio
    out["mid_range"] = mid_range
    out["lower_half"] = lower_half.astype(float)
    return out


def generate_signals(df, n_bars, atr_n, exp_mult, drift_max, max_hold):
    n_bars = int(n_bars)
    atr_n = int(atr_n)
    max_hold = int(max_hold)

    ind = indicators(df, n_bars, atr_n, exp_mult, drift_max, max_hold)
    close = df["close"]

    expansion_ok = ind["expansion_ratio"] > exp_mult
    drift_ok = ind["drift_ratio"] < drift_max
    lower_half_ok = ind["lower_half"] > 0.5

    valid = ind["R_mean"].notna() & ind["drift_ratio"].notna()

    raw_entry = expansion_ok & drift_ok & lower_half_ok & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = close.values
    mid_vals = ind["mid_range"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    target_mid = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            reached_mid = close_vals[i] >= target_mid
            timed_out = bars_held >= max_hold
            if reached_mid or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_mid = np.nan
            # No se permiten nuevas entradas mientras se está en posición.
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            target_mid = mid_vals[i]

    return entries, exits