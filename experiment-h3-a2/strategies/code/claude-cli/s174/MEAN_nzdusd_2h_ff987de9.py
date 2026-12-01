import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_banda": (10, 60, "int"),
    "k_band": (1.0, 3.5, "float"),
    "n_ef": (5, 30, "int"),
    "u_ef": (0.15, 0.6, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_banda, k_band, n_ef, u_ef, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n_banda).mean()
    desv = close.rolling(n_banda).std()
    banda_inf = media - k_band * desv
    banda_inv = media - 2.5 * k_band * desv

    net_change = (close - close.shift(n_ef)).abs()
    gross_change = close.diff().abs().rolling(n_ef).sum()
    eficiencia = net_change / gross_change.replace(0.0, np.nan)

    rango_barra = high - low
    rango_medio_50 = rango_barra.rolling(50).mean()

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inf"] = banda_inf
    out["banda_invalidacion"] = banda_inv
    out["eficiencia"] = eficiencia
    out["rango_barra"] = rango_barra
    out["rango_medio_50"] = rango_medio_50
    return out


def generate_signals(df, n_banda, k_band, n_ef, u_ef, hold_max):
    ind = indicators(df, n_banda, k_band, n_ef, u_ef, hold_max)
    close = df["close"]

    cond_banda = close <= ind["banda_inf"]
    cond_rango = ind["eficiencia"] < u_ef
    cond_expansion = ind["rango_barra"] <= 2.5 * ind["rango_medio_50"]

    valido = (
        ind["media"].notna()
        & ind["desv"].notna()
        & ind["eficiencia"].notna()
        & ind["rango_medio_50"].notna()
    )

    entries_raw = cond_banda & cond_rango & cond_expansion & valido

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    close_vals = close.values
    media_vals = ind["media"].values
    banda_inv_vals = ind["banda_invalidacion"].values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            c = close_vals[i]
            m = media_vals[i]
            inv = banda_inv_vals[i]

            salir_reversion = (not np.isnan(m)) and (c >= m)
            salir_tiempo = barras_en_pos >= hold_max
            salir_invalidacion = (not np.isnan(inv)) and (c < inv)

            if salir_reversion or salir_tiempo or salir_invalidacion:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits