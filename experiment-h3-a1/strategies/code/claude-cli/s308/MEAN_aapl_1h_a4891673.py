import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (3, 15, "int"),
    "k_caida": (0.5, 3.0, "float"),
    "k_objetivo": (0.3, 2.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, atr_n, lookback, k_caida, k_objetivo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    max_close_lb = close.rolling(lookback, min_periods=lookback).max()
    caida = max_close_lb - close

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida"] = caida
    out["pos_en_rango"] = pos_en_rango
    out["umbral_caida"] = k_caida * atr
    return out


def generate_signals(df, atr_n, lookback, k_caida, k_objetivo, hold_max):
    ind = indicators(df, atr_n, lookback, k_caida, k_objetivo, hold_max)
    close = df["close"]

    atr = ind["atr"]
    caida = ind["caida"]
    pos_en_rango = ind["pos_en_rango"]

    cierra_arriba_del_propio_minimo = pos_en_rango > 0.25

    entry_cond = (
        (caida >= k_caida * atr)
        & cierra_arriba_del_propio_minimo
        & atr.notna()
        & caida.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    close_vals = close.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_pos:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_pos = True
                entry_price = close_vals[i]
                entry_atr = atr.iloc[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            objetivo = entry_price + k_objetivo * entry_atr
            corte = entry_price - 2 * k_objetivo * entry_atr
            c = close_vals[i]
            salir = (c >= objetivo) or (c <= corte) or (bars_in_pos >= hold_max)
            if salir:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0

    return entries, exits