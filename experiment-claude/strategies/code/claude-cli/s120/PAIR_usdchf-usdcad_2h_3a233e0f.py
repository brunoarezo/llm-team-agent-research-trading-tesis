import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_retorno": (20, 120, "int"),
    "ventana_z": (60, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df_a, df_b, ventana_retorno, ventana_z, umbral_entrada, umbral_salida, hold_max):
    log_ret_a = np.log(df_a["close"] / df_a["close"].shift(1))
    log_ret_b = np.log(df_b["close"] / df_b["close"].shift(1))

    ret_acum_a = log_ret_a.rolling(window=ventana_retorno, min_periods=ventana_retorno).sum()
    ret_acum_b = log_ret_b.rolling(window=ventana_retorno, min_periods=ventana_retorno).sum()

    spread = ret_acum_a - ret_acum_b

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = ret_acum_a
    out["ret_acum_b"] = ret_acum_b
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_retorno, ventana_z, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_retorno, ventana_z, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)
    z_vals = z.values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif zi > umbral_entrada:
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_pos += 1
            salir = (abs(zi) < umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto