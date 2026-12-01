import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "max_hold": (5, 40, "int"),
    "umbral_stop": (2.0, 4.0, "float"),
    "pendiente_max": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, max_hold, umbral_stop, pendiente_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=1)
    desv_safe = desv.where(desv > 0)

    z = (spread - media) / desv_safe

    # pendiente de la media en unidades de desviación, por bloques de 50 barras
    media_pasada = media.shift(50)
    pendiente_50 = (media - media_pasada) / desv_safe

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente_50"] = pendiente_50
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, max_hold, umbral_stop, pendiente_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, max_hold, umbral_stop, pendiente_max)

    z = ind["z"].to_numpy(dtype=float, copy=True)
    pendiente = ind["pendiente_50"].to_numpy(dtype=float, copy=True)
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        pi = pendiente[i]

        if posicion == 0:
            if np.isnan(zi) or np.isnan(pi):
                continue
            if abs(pi) >= pendiente_max:
                continue
            if zi < -umbral_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if not np.isnan(zi):
                if posicion == 1 and zi >= 0.0:
                    salir = True
                elif posicion == -1 and zi <= 0.0:
                    salir = True
                elif abs(zi) > umbral_stop:
                    salir = True

            if barras_en_posicion >= max_hold:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=ind.index)
    salidas_largo = pd.Series(salidas_largo, index=ind.index)
    entradas_corto = pd.Series(entradas_corto, index=ind.index)
    salidas_corto = pd.Series(salidas_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto