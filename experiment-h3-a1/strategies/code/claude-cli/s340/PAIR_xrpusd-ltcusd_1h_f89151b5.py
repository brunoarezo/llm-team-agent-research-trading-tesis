import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (12, 240, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max)
    zscore = ind["zscore"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversión = valido and abs(zi) < z_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_reversión or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_reversión or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto