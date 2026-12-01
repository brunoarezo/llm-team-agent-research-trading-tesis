import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 0.6, "float"),
    "hold_max": (2, 40, "int"),
    "ancho_ventana_barras": (1, 8, "int"),
}

_OPEN_START_MIN = 9 * 60 + 30  # 09:30
_CLOSE_END_MIN = 16 * 60       # 16:00


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, ancho_ventana_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    minutos = pd.Series(df_a.index.hour * 60 + df_a.index.minute, index=df_a.index)

    ancho_min = 15 * ancho_ventana_barras
    open_end_min = _OPEN_START_MIN + ancho_min
    close_start_min = _CLOSE_END_MIN - ancho_min
    ultima_barra_min = _CLOSE_END_MIN - 15

    en_apertura = (minutos >= _OPEN_START_MIN) & (minutos < open_end_min)
    en_cierre = (minutos >= close_start_min) & (minutos < _CLOSE_END_MIN)
    en_ventana = en_apertura | en_cierre
    fin_sesion = minutos >= ultima_barra_min

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_ventana"] = en_ventana
    out["fin_sesion"] = fin_sesion
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, ancho_ventana_barras):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, ancho_ventana_barras)
    z = ind["z"]
    en_ventana = ind["en_ventana"]
    fin_sesion = ind["fin_sesion"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z.iloc[i]
        ventana_ok = bool(en_ventana.iloc[i])
        fin_ok = bool(fin_sesion.iloc[i])

        if posicion != 0:
            barras_en_posicion += 1
            salir = False
            if not math.isnan(zi) and abs(zi) < exit_z:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if fin_ok:
                salir = True
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            continue

        if not ventana_ok or fin_ok or math.isnan(zi):
            continue

        if zi < -entry_z:
            entradas_largo.iloc[i] = True
            posicion = 1
            barras_en_posicion = 0
        elif zi > entry_z:
            entradas_corto.iloc[i] = True
            posicion = -1
            barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto