import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pct_caida": (1.0, 10.0, "float"),
    "pct_actividad": (5.0, 20.0, "float"),
    "ventana_dist": (500, 2000, "int"),
    "hold_bars": (2, 16, "int"),
}


def indicators(df, pct_caida, pct_actividad, ventana_dist, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # Distribuciones calculadas sobre barras cerradas y desplazadas una barra
    # (shift(1) para no incluir la barra actual en su propio percentil).
    ret_shifted = ret.shift(1)
    vol_shifted = volume.shift(1)

    caida_umbral = ret_shifted.rolling(ventana_dist, min_periods=ventana_dist).quantile(
        pct_caida / 100.0
    )
    actividad_umbral = vol_shifted.rolling(ventana_dist, min_periods=ventana_dist).quantile(
        1.0 - pct_actividad / 100.0
    )

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango
    punto_medio = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["volume"] = volume
    out["caida_umbral"] = caida_umbral
    out["actividad_umbral"] = actividad_umbral
    out["pos_en_rango"] = pos_en_rango
    out["punto_medio"] = punto_medio
    return out


def generate_signals(df, pct_caida, pct_actividad, ventana_dist, hold_bars):
    ind = indicators(df, pct_caida, pct_actividad, ventana_dist, hold_bars)
    close = df["close"]

    cond_caida = ind["ret"] < ind["caida_umbral"]
    cond_actividad = ind["volume"] > ind["actividad_umbral"]
    cond_cierre_bajo = ind["pos_en_rango"] < (1.0 / 3.0)

    entries = (cond_caida & cond_actividad & cond_cierre_bajo).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    punto_medio_vals = ind["punto_medio"].to_numpy()

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if not np.isnan(punto_medio_vals[i]) and close_vals[j] >= punto_medio_vals[i]:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        if salida_idx < n:
            exits.iloc[salida_idx] = True

    return entries, exits