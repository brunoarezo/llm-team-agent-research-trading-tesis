import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_pct": (30.0, 90.0, "float"),
}

_VOL_LOOKBACK = 500  # ventana fija para el filtro de "residuo vivo"


def _serie_z(df_a, df_b, ventana):
    serie = np.log(df_a["close"]) + np.log(df_b["close"])  # equivale a log(A/B)
    media = serie.rolling(window=ventana, min_periods=ventana).mean()
    desv = serie.rolling(window=ventana, min_periods=ventana).std()
    z = (serie - media) / desv
    return serie, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct):
    serie, media, desv, z = _serie_z(df_a, df_b, ventana)

    min_p = max(ventana, 50)
    vol_umbral = desv.rolling(window=_VOL_LOOKBACK, min_periods=min_p).quantile(
        vol_pct / 100.0
    )
    vol_ok = (desv > vol_umbral).astype(float)

    out = pd.DataFrame(
        {
            "serie": serie,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_umbral": vol_umbral,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct)
    z = ind["z"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy()

    n = len(df_a)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue
        filtro = vol_ok[i] > 0.5

        if posicion == 0:
            if filtro and zi < -entry_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro and zi > entry_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = (abs(zi) < exit_z) or (barras_en_pos >= hold_max)
            if posicion == 1 and salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )