import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_z": (20, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "max_vol_spread": (1.2, 4.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df_a, df_b, vent_z, umbral_z, max_vol_spread, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    s = s.reindex(close_a.index.union(close_b.index)).sort_index()
    s = s.loc[close_a.index.intersection(close_b.index)]

    media = s.rolling(vent_z, min_periods=vent_z).mean()
    desv = s.rolling(vent_z, min_periods=vent_z).std()
    z = (s - media) / desv

    mediana_vol = desv.rolling(250, min_periods=50).median()
    vol_ratio = desv / mediana_vol

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_vol"] = mediana_vol
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, vent_z, umbral_z, max_vol_spread, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, vent_z, umbral_z, max_vol_spread, umbral_salida, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    filtro_vol = vol_ratio <= max_vol_spread

    z_vals = z.values
    filtro_vals = filtro_vol.values

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    umbral_extremo = 2.0 * umbral_z

    for i in range(n):
        zv = z_vals[i]
        fv = filtro_vals[i]

        if np.isnan(zv):
            continue

        if posicion == 0:
            if fv and zv < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif fv and zv > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salida_reversion = abs(zv) < umbral_salida
            salida_tiempo = barras_en_pos >= hold_max
            salida_adversa = zv > umbral_extremo
            if salida_reversion or salida_tiempo or salida_adversa:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salida_reversion = abs(zv) < umbral_salida
            salida_tiempo = barras_en_pos >= hold_max
            salida_adversa = zv < -umbral_extremo
            if salida_reversion or salida_tiempo or salida_adversa:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto