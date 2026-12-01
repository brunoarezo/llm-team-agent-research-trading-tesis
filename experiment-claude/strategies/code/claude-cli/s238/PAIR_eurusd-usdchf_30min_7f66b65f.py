import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "hora_ini": (0, 17, "int"),
}


def _sesion_mask(index, hora_ini):
    hora_fin = (hora_ini + 6) % 24
    horas = index.hour
    if hora_ini < hora_fin:
        return (horas >= hora_ini) & (horas < hora_fin)
    else:
        return (horas >= hora_ini) | (horas < hora_fin)


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, hora_ini):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - media) / desv
    en_sesion = _sesion_mask(spread.index, hora_ini)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_sesion"] = en_sesion
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, hora_ini):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, hora_ini)
    z = ind["z"]
    en_sesion = ind["en_sesion"]
    valido = z.notna()

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    sesion_vals = en_sesion.to_numpy()
    valido_vals = valido.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        sesion_i = sesion_vals[i]

        if posicion == 0:
            if sesion_i and zi < -z_entry:
                el[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif sesion_i and zi > z_entry:
                ec[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto