import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.8, 2.5, "float"),
    "hold_bars": (4, 24, "int"),
    "stop_atr_mult": (0.5, 2.5, "float"),
}


def indicators(df, n_rango, atr_n, k_atr, hold_bars, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango previo (excluye la barra actual): min/max de las n_rango barras anteriores
    range_low_prev = low.shift(1).rolling(window=n_rango, min_periods=n_rango).min()
    range_high_prev = high.shift(1).rolling(window=n_rango, min_periods=n_rango).max()
    range_mean_prev = close.shift(1).rolling(window=n_rango, min_periods=n_rango).mean()

    # True range y ATR (Wilder simple con rolling mean, sin datos futuros)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Punto medio de la barra propia (mide absorción intrabarra)
    bar_mid = low + 0.5 * (high - low)

    # Condiciones continuas
    perfora_min = (low < range_low_prev).astype(float)
    recupera_mid = (close - bar_mid)
    dislocacion_material = (tr - k_atr * atr)

    out = pd.DataFrame(index=df.index)
    out["range_low_prev"] = range_low_prev
    out["range_high_prev"] = range_high_prev
    out["range_mean_prev"] = range_mean_prev
    out["tr"] = tr
    out["atr"] = atr
    out["bar_mid"] = bar_mid
    out["perfora_min"] = perfora_min
    out["recupera_mid"] = recupera_mid
    out["dislocacion_material"] = dislocacion_material
    return out


def generate_signals(df, n_rango, atr_n, k_atr, hold_bars, stop_atr_mult):
    ind = indicators(df, n_rango, atr_n, k_atr, hold_bars, stop_atr_mult)

    close = df["close"]
    low = df["low"]

    cond_a = low < ind["range_low_prev"]
    cond_b = close > ind["bar_mid"]
    cond_c = ind["tr"] > (k_atr * ind["atr"])

    valid = ind["range_low_prev"].notna() & ind["atr"].notna()

    raw_entry = cond_a & cond_b & cond_c & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan

    close_vals = close.values
    low_vals = low.values
    mean_vals = ind["range_mean_prev"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            hit_mean = (not np.isnan(mean_vals[i])) and (close_vals[i] > mean_vals[i])
            hit_time = bars_held >= hold_bars
            hit_stop = (not np.isnan(entry_atr)) and (
                close_vals[i] < (entry_low - stop_atr_mult * entry_atr)
            )

            if hit_mean or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan

    return entries, exits