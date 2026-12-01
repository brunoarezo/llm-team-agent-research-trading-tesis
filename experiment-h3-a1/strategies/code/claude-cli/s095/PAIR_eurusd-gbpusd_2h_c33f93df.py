import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _residual(df_a, df_b, ma_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    residual = log_a - log_b
    media = residual.rolling(window=ma_n, min_periods=ma_n).mean()
    desviacion = residual.rolling(window=ma_n, min_periods=ma_n).std()
    return residual, media, desviacion


def indicators(df_a, df_b, ma_n, z_in, z_out, hold_max):
    residual, media, desviacion = _residual(df_a, df_b, ma_n)
    z = (residual - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["residual"] = residual
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ma_n, z_in, z_out, hold_max):
    residual, media, desviacion = _residual(df_a, df_b, ma_n)
    z = (residual - media) / desviacion

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = abs(zi) < z_out
            salir_por_tiempo = barras_en_posicion >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto