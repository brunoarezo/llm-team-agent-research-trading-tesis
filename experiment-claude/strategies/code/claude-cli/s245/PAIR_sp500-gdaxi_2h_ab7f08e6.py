import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (8, 40, "int"),
}


def _session_mask(index):
    horas = index.hour
    return (horas >= 14) & (horas < 20)


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    e = r - media
    desvest = e.rolling(window=ventana, min_periods=ventana).std()
    z = e / desvest.replace(0.0, np.nan)

    en_sesion = pd.Series(_session_mask(idx), index=idx)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media_r"] = media
    out["e"] = e
    out["desvest_e"] = desvest
    out["z"] = z
    out["en_sesion"] = en_sesion

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max)
    idx = ind.index
    z = ind["z"]
    en_sesion = ind["en_sesion"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()
    sesion_vals = en_sesion.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        zpi = z_prev_vals[i]
        sesion = bool(sesion_vals[i]) if not pd.isna(sesion_vals[i]) else False

        if math.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if not sesion:
                continue

            ya_extendido = (not math.isnan(zpi)) and (
                (zi < 0 and zpi < -z_in) or (zi > 0 and zpi > z_in)
            )

            if zi < -z_in and not ya_extendido:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in and not ya_extendido:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = (abs(zi) < z_out) or (barras_en_pos >= hold_max) or (abs(zi) > 4.0)

            if posicion == 1 and salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto