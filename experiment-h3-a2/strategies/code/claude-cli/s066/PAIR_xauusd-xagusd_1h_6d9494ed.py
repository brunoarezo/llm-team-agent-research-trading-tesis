import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (100, 600, "int"),
    "umbral_entrada": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "corr_min": (0.3, 0.9, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, corr_min, hold_max):
    # df_a = xauusd (oro), df_b = xagusd (plata)
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desviacion = spread.rolling(ventana).std()
    z = (spread - media) / desviacion

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    corr = ret_a.rolling(ventana).corr(ret_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["corr"] = corr
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, corr_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, corr_min, hold_max)
    z = ind["z"]
    corr = ind["corr"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    corr_vals = corr.values

    for i in range(n):
        zi = z_vals[i]
        ci = corr_vals[i]

        if np.isnan(zi) or np.isnan(ci):
            continue

        if posicion == 0:
            if zi < -umbral_entrada and ci > corr_min:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada and ci > corr_min:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = (abs(zi) < umbral_salida) or (barras_en_posicion >= hold_max)

            if posicion == 1 and salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto