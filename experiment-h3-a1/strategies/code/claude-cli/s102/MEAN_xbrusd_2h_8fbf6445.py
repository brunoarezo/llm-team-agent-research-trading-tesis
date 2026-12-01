import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 5, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.3, 2.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_barras, atr_n, k_atr, stop_atr, hold_max):
    close = df["close"]
    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    sma = close.rolling(atr_n).mean()

    # Descenso acumulado de los últimos n_barras cierres consecutivos.
    diffs = close.diff()
    descenso_consecutivo = (diffs < 0).rolling(n_barras).sum() == n_barras
    caida_acumulada = close.shift(n_barras) - close
    caida_en_atr = caida_acumulada / atr

    rango_actual = tr
    rango_anterior = tr.shift(1)
    contraccion_rango = rango_actual < rango_anterior

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["sma"] = sma
    out["descenso_consecutivo"] = descenso_consecutivo.astype(float)
    out["caida_acumulada"] = caida_acumulada
    out["caida_en_atr"] = caida_en_atr
    out["contraccion_rango"] = contraccion_rango.astype(float)
    out["umbral_k_atr"] = k_atr
    out["stop_atr"] = stop_atr
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_barras, atr_n, k_atr, stop_atr, hold_max):
    ind = indicators(df, n_barras, atr_n, k_atr, stop_atr, hold_max)
    close = df["close"]

    cond_a = ind["descenso_consecutivo"] == 1.0
    cond_b = ind["caida_en_atr"] >= k_atr
    cond_c = ind["contraccion_rango"] == 1.0

    entries_raw = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    entry_idx = -1

    sma = ind["sma"]
    atr = ind["atr"]

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i] and not np.isnan(sma.iloc[i]) and not np.isnan(atr.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close.iloc[i]
                entry_idx = i
        else:
            price = close.iloc[i]
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * atr.iloc[entry_idx]

            hit_target = price > sma.iloc[i] if not np.isnan(sma.iloc[i]) else False
            hit_hold = bars_held >= hold_max
            hit_stop = price < stop_level if not np.isnan(stop_level) else False

            if hit_target or hit_hold or hit_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits