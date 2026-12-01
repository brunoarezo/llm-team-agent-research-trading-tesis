import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "max_bars": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, vol_cap, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / sigma

    # Mediana anual "hasta la fecha" (sin mirar al futuro): barras por año
    # aproximadas a partir del timeframe de 2h -> ~12 barras/día -> ~4380/año.
    barras_por_anio = 4380
    sigma_mediana_anual = sigma.rolling(
        window=barras_por_anio, min_periods=ventana
    ).median()

    vol_ratio = sigma / sigma_mediana_anual
    estable = vol_ratio <= vol_cap

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    out["estable"] = estable

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, vol_cap, max_bars):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, vol_cap, max_bars)
    z = ind["z"]
    estable = ind["estable"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    z_vals = z.values
    estable_vals = estable.values

    for i in range(n):
        zi = z_vals[i]
        est_i = estable_vals[i]

        if math.isnan(zi):
            continue

        if posicion == 0:
            if est_i and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif est_i and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -exit_z or barras_en_pos >= max_bars:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= exit_z or barras_en_pos >= max_bars:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto