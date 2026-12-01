import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    hora_utc = pd.Series(df_a.index.hour, index=df_a.index)
    horario_activo = (hora_utc >= 7) & (hora_utc <= 20)

    umbral_stop = umbral_entrada + 2.0

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["horario_activo"] = horario_activo
    out["umbral_stop"] = umbral_stop

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    horario = ind["horario_activo"]
    umbral_stop = ind["umbral_stop"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    horario_vals = horario.to_numpy()
    stop_vals = umbral_stop.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        activo = horario_vals[i]
        stop_i = stop_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if not activo:
                continue
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if abs(zi) < umbral_salida:
                salir = True
            elif abs(zi) > stop_i:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto