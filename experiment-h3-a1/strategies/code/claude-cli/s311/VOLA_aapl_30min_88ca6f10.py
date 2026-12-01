import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "vol_lookback": (20, 60, "int"),
    "hold_max": (2, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, exp_mult, vol_lookback, hold_max):
    tr = _true_range(df)
    atr_avg = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    range_expansion_ratio = tr / atr_avg

    bar_range = df["high"] - df["low"]
    midpoint = df["low"] + 0.5 * bar_range
    close_lower_half = (df["close"] <= midpoint).astype(float)

    vol_median = df["volume"].rolling(vol_lookback, min_periods=vol_lookback).median().shift(1)
    volume_ratio = df["volume"] / vol_median

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_avg"] = atr_avg
    out["range_expansion_ratio"] = range_expansion_ratio
    out["bar_midpoint"] = midpoint
    out["close_lower_half"] = close_lower_half
    out["volume_ratio"] = volume_ratio
    out["tr_below_avg"] = (tr < atr_avg).astype(float)
    return out


def generate_signals(df, atr_n, exp_mult, vol_lookback, hold_max):
    ind = indicators(df, atr_n, exp_mult, vol_lookback, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Detectar nuevo día para forzar cierre de sesión (última barra del día)
    dates = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize()
    dates = pd.Series(dates, index=df.index)
    next_date = dates.shift(-1)
    is_last_bar_of_session = (next_date != dates) | next_date.isna()

    signal_condition = (
        (ind["range_expansion_ratio"] > exp_mult)
        & (ind["close_lower_half"] > 0.5)
        & (ind["volume_ratio"] > 1.0)
    )
    # La señal se evalúa sobre la barra cerrada anterior; la entrada ocurre
    # en la apertura de la barra siguiente -> desplazamos la señal un paso.
    entry_trigger = signal_condition.shift(1).fillna(False)

    in_position = False
    entry_idx = -1
    signal_midpoint = np.nan

    tr_vals = ind["true_range"].values
    atr_avg_vals = ind["atr_avg"].values
    midpoint_vals = ind["bar_midpoint"].values
    close_vals = df["close"].values
    entry_trigger_vals = entry_trigger.values
    last_bar_vals = is_last_bar_of_session.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_trigger_vals[i]:
                # el punto medio de la barra de señal es el de la barra previa (i-1)
                if i - 1 >= 0 and not np.isnan(midpoint_vals[i - 1]):
                    entries_arr[i] = True
                    in_position = True
                    entry_idx = i
                    signal_midpoint = midpoint_vals[i - 1]
        else:
            bars_held = i - entry_idx
            hit_midpoint = close_vals[i] >= signal_midpoint
            range_contracted = (
                not np.isnan(atr_avg_vals[i]) and tr_vals[i] < atr_avg_vals[i]
            )
            force_exit_hold = bars_held >= hold_max
            force_exit_session = last_bar_vals[i]

            if hit_midpoint or range_contracted or force_exit_hold or force_exit_session:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                signal_midpoint = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits