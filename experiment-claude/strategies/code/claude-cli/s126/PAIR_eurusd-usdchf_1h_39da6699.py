import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "hora_inicio": (6, 14, "int"),
}


def _sesion_activa(index, hora_inicio, horas_activas=8):
    horas = index.hour
    fin = (hora_inicio + horas_activas) % 24
    if hora_inicio < fin:
        return (horas >= hora_inicio) & (horas < fin)
    else:
        return (horas >= hora_inicio) | (horas < fin)


def indicators(df_a, df_b, z_ventana, z_entrada, z_salida, hold_max, hora_inicio):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_spread = np.log(close_a) + np.log(close_b)

    media = log_spread.rolling(window=z_ventana, min_periods=z_ventana).mean()
    desv = log_spread.rolling(window=z_ventana, min_periods=z_ventana).std()

    z = (log_spread - media) / desv.replace(0.0, np.nan)

    en_sesion = pd.Series(_sesion_activa(idx, hora_inicio), index=idx)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media": media,
            "desv": desv,
            "z": z,
            "en_sesion": en_sesion,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_ventana, z_entrada, z_salida, hold_max, hora_inicio):
    ind = indicators(df_a, df_b, z_ventana, z_entrada, z_salida, hold_max, hora_inicio)
    idx = ind.index
    z = ind["z"]
    en_sesion = ind["en_sesion"]

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    sesion_vals = en_sesion.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        si = sesion_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if si and zi < -z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif si and zi > z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto