import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 23, "int"),
    "ancho_ventana": (2, 8, "int"),
    "pct_max": (0.10, 0.40, "float"),
    "hold_bars": (2, 16, "int"),
    "rango_min_bps": (10, 60, "float"),
}


def indicators(df, hora_ini, ancho_ventana, pct_max, hold_bars, rango_min_bps):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(window=24, min_periods=24).max()
    roll_min = low.rolling(window=24, min_periods=24).min()
    rng = roll_max - roll_min
    eps = 1e-9

    pct = (close - roll_min) / (rng + eps)
    rng_bps = (rng / close) * 10000.0

    hour = df.index.hour
    hour = pd.Series(hour, index=df.index)

    ventana = [(hora_ini + i) % 24 for i in range(ancho_ventana)]
    en_ventana = hour.isin(ventana)

    out = pd.DataFrame(index=df.index)
    out["pct"] = pct
    out["rango_bps"] = rng_bps
    out["en_ventana"] = en_ventana
    out["hour"] = hour

    return out


def generate_signals(df, hora_ini, ancho_ventana, pct_max, hold_bars, rango_min_bps):
    ind = indicators(df, hora_ini, ancho_ventana, pct_max, hold_bars, rango_min_bps)

    pct = ind["pct"]
    rango_bps = ind["rango_bps"]
    en_ventana = ind["en_ventana"]

    cond_entrada = en_ventana & (pct <= pct_max) & (rango_bps >= rango_min_bps)
    cond_entrada = cond_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    pct_values = pct.values
    cond_values = cond_entrada.values

    for i in range(n):
        if not in_position:
            if cond_values[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            pv = pct_values[i]
            salida_por_reversion = (not math.isnan(pv)) and (pv >= 0.65)
            salida_por_tiempo = bars_in_pos >= hold_bars
            if salida_por_reversion or salida_por_tiempo:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits