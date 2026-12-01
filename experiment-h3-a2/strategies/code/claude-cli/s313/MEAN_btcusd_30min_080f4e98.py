import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_bars": (2, 12, "int"),
    "k_drop": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, drop_bars, k_drop, vol_mult, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    close_prev = df["close"].shift(1)
    close_ref = df["close"].shift(1 + drop_bars)
    caida = (close_prev - close_ref) / atr.shift(1)

    vol_avg = df["volume"].rolling(atr_n, min_periods=atr_n).mean()
    actividad = df["volume"].shift(1) / vol_avg.shift(1)

    rango = df["high"] - df["low"]
    rango_prev = rango.shift(1)
    rango_prev2 = rango.shift(2)
    contraccion = rango_prev < rango_prev2

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida"] = caida
    out["actividad"] = actividad
    out["rango_prev"] = rango_prev
    out["rango_prev2"] = rango_prev2
    out["contraccion"] = contraccion.astype(float)
    out["close_ref"] = close_ref
    return out


def generate_signals(df, atr_n, drop_bars, k_drop, vol_mult, hold_bars):
    ind = indicators(df, atr_n, drop_bars, k_drop, vol_mult, hold_bars)

    cond_caida = ind["caida"] < -k_drop
    cond_actividad = ind["actividad"] > vol_mult
    cond_contraccion = ind["contraccion"] > 0.5

    entries = (cond_caida & cond_actividad & cond_contraccion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values
    close_ref_vals = ind["close_ref"].values
    entry_idx_list = np.where(entries.values)[0]

    stop_atr = 2.5  # fijo: parte de la mecánica de salida, no de la selección de entradas

    for i in entry_idx_list:
        entry_price = close[i]
        atr_at_entry = atr_vals[i]
        ref_level = close_ref_vals[i]
        target = np.nan
        if not np.isnan(ref_level) and not np.isnan(atr_at_entry):
            target = ref_level - 0.5 * atr_at_entry

        exit_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            c = close[j]
            hit_target = (not np.isnan(target)) and (c >= target)
            hit_stop = (not np.isnan(atr_at_entry)) and (c <= entry_price - stop_atr * atr_at_entry)
            if hit_target or hit_stop:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits