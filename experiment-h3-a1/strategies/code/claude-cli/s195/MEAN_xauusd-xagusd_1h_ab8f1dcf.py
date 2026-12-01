import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "hora_ini": (0, 23, "int"),
}


def _sesion_horas(hora_ini):
    # Ventana fija de 8 horas de solapamiento Londres-Nueva York, ancla movil.
    ancho = 8
    return [(hora_ini + i) % 24 for i in range(ancho)]


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, hora_ini):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    horas = _sesion_horas(hora_ini)
    en_sesion = spread.index.hour.isin(horas)
    en_sesion = pd.Series(en_sesion, index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_sesion"] = en_sesion
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, hora_ini):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, hora_ini)
    z = ind["z"]
    en_sesion = ind["en_sesion"]

    z_prev = z.shift(1)

    idx = z.index
    n = len(idx)

    cruce_baja = (z < -entry_z) & (z_prev >= -entry_z)
    cruce_alta = (z > entry_z) & (z_prev <= entry_z)

    entradas_largo_raw = (cruce_baja & en_sesion).fillna(False)
    entradas_corto_raw = (cruce_alta & en_sesion).fillna(False)

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    entradas_largo_vals = entradas_largo_raw.values
    entradas_corto_vals = entradas_corto_raw.values

    out_entradas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_abierta = 0

    for i in range(n):
        zt = z_vals[i]

        if posicion == 1:
            barras_abierta += 1
            zt_valida = not np.isnan(zt)
            debe_salir = (zt_valida and abs(zt) < exit_z) or (barras_abierta >= hold_max)
            if debe_salir:
                out_salidas_largo[i] = True
                posicion = 0
                barras_abierta = 0
                continue

        elif posicion == -1:
            barras_abierta += 1
            zt_valida = not np.isnan(zt)
            debe_salir = (zt_valida and abs(zt) < exit_z) or (barras_abierta >= hold_max)
            if debe_salir:
                out_salidas_corto[i] = True
                posicion = 0
                barras_abierta = 0
                continue

        if posicion == 0:
            if entradas_largo_vals[i]:
                out_entradas_largo[i] = True
                posicion = 1
                barras_abierta = 0
            elif entradas_corto_vals[i]:
                out_entradas_corto[i] = True
                posicion = -1
                barras_abierta = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto