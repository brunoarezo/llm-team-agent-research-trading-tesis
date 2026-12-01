import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hora_corte": (10, 20, "int"),
    "hold_max": (4, 40, "int"),
}


def _weekday_hour(index):
    weekday = pd.Series(index.dayofweek, index=index)
    hour = pd.Series(index.hour, index=index)
    return weekday, hour


def indicators(df_a, df_b, z_ventana, z_entrada, z_salida, hora_corte, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=z_ventana, min_periods=z_ventana).mean().shift(1)
    desv = spread.rolling(window=z_ventana, min_periods=z_ventana).std().shift(1)

    z = (spread - media) / desv.replace(0, np.nan)

    weekday, hour = _weekday_hour(spread.index)
    ventana_viernes = (weekday == 4) & (hour >= hora_corte)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ventana_viernes"] = ventana_viernes
    return out


def generate_signals(df_a, df_b, z_ventana, z_entrada, z_salida, hora_corte, hold_max):
    ind = indicators(df_a, df_b, z_ventana, z_entrada, z_salida, hora_corte, hold_max)
    z = ind["z"]
    ventana_viernes = ind["ventana_viernes"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vf_vals = ventana_viernes.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vfi = vf_vals[i]
        valido = not math.isnan(zi) if zi is not None else False
        try:
            valido = valido and not np.isnan(zi)
        except TypeError:
            valido = False

        if posicion == 0:
            if valido and vfi:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            forzar_salida = barras_en_pos >= hold_max
            if posicion == 1:
                condicion_salida = (valido and abs(zi) < z_salida) or forzar_salida
                if condicion_salida:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                condicion_salida = (valido and abs(zi) < z_salida) or forzar_salida
                if condicion_salida:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto