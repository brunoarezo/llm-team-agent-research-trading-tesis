import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.2, 2.5, "float"),
    "centro_tol": (0.10, 0.35, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, k_exp, centro_tol, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()

    rango = high - low
    punto_medio = (high + low) / 2.0
    dist_centro = (close - punto_medio).abs()
    # distancia relativa al centro del rango de la propia barra
    dist_centro_rel = dist_centro / rango.replace(0, np.nan)

    ma = close.rolling(ma_n).mean()

    expansion_ratio = rango / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rango"] = rango
    out["punto_medio"] = punto_medio
    out["dist_centro_rel"] = dist_centro_rel
    out["ma"] = ma
    out["expansion_ratio"] = expansion_ratio
    return out


def generate_signals(df, atr_n, k_exp, centro_tol, ma_n, hold_max):
    ind = indicators(df, atr_n, k_exp, centro_tol, ma_n, hold_max)

    close = df["close"]
    atr = ind["atr"]
    rango = ind["rango"]
    dist_centro_rel = ind["dist_centro_rel"]
    ma = ind["ma"]

    expansion_extrema = rango > (k_exp * atr)
    cierre_central = dist_centro_rel < centro_tol
    filtro_tendencia = close > ma

    datos_validos = atr.notna() & ma.notna() & dist_centro_rel.notna()

    entries = expansion_extrema & cierre_central & filtro_tendencia & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    normalizacion = (rango < atr).fillna(False)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    normalizacion_arr = normalizacion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if normalizacion_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits