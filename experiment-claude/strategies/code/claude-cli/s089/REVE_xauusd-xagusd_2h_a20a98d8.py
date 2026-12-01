import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (12, 96, "int"),
    "hora_ini": (6, 10, "int"),
}

_HORA_FIN = 17  # fin fijo de la ventana Londres-NY (UTC), no es parámetro libre


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, hora_ini):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / sigma

    horas = pd.Series(log_ratio.index.hour, index=log_ratio.index)
    en_ventana = (horas >= hora_ini) & (horas < _HORA_FIN)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, hora_ini):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, hora_ini)
    zscore = ind["zscore"]
    en_ventana = ind["en_ventana"]

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_vals = zscore.to_numpy()
    ventana_ok = en_ventana.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        valido = ventana_ok[i] and not np.isnan(z)

        if posicion == 0:
            if valido:
                if z < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = valido and abs(z) < umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto