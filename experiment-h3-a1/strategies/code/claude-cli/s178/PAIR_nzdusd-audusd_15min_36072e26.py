import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hora_ini": (0, 23, "int"),
    "ventana_horas": (4, 10, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, hora_ini, ventana_horas, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # log-cociente nzdusd/audusd (df_a = nzdusd, df_b = audusd)
    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desviacion_valida = desviacion.where(desviacion > 0, np.nan)
    zscore = (log_ratio - media) / desviacion_valida

    horas = pd.Series(df_a.index.hour, index=df_a.index).astype(float)
    offset_horas = (horas - float(hora_ini)) % 24.0
    en_sesion = offset_horas < float(ventana_horas)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "en_sesion": en_sesion,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hora_ini, ventana_horas, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, hora_ini, ventana_horas, hold_max)

    z_vals = ind["zscore"].to_numpy(dtype=float, copy=True)
    sesion_vals = ind["en_sesion"].to_numpy(dtype=bool, copy=True)

    n = len(ind)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        si = bool(sesion_vals[i])
        valido = not math.isnan(zi)
        posicion_inicio = posicion

        if posicion_inicio != 0:
            barras_en_pos += 1
            cruce_cero = False
            if valido:
                if posicion_inicio == 1 and zi >= 0.0:
                    cruce_cero = True
                elif posicion_inicio == -1 and zi <= 0.0:
                    cruce_cero = True
            sale_sesion = not si
            hold_excedido = barras_en_pos >= hold_max

            if cruce_cero or sale_sesion or hold_excedido:
                if posicion_inicio == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion_inicio == 0 and valido and si:
            if zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=ind.index)
    salidas_largo = pd.Series(salidas_largo, index=ind.index)
    entradas_corto = pd.Series(entradas_corto, index=ind.index)
    salidas_corto = pd.Series(salidas_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto