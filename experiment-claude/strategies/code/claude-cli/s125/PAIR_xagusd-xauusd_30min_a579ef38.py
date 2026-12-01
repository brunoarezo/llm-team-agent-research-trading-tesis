import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_fast": (10, 60, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "max_hold": (5, 40, "int"),
    "vol_lookback": (50, 150, "int"),
}


def indicators(df_a, df_b, n_fast, entry_z, stop_z, max_hold, vol_lookback):
    n_fast = int(n_fast)
    vol_lookback = int(vol_lookback)

    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=n_fast, min_periods=n_fast).mean()
    desviacion = r.rolling(window=n_fast, min_periods=n_fast).std()

    z = (r - media) / desviacion.replace(0, np.nan)

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    vol_combinado = vol_a.fillna(0) + vol_b.fillna(0)
    vol_media = vol_combinado.rolling(window=vol_lookback, min_periods=vol_lookback).mean()
    filtro_actividad = vol_combinado > vol_media

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_combinado"] = vol_combinado
    out["vol_media"] = vol_media
    out["filtro_actividad"] = filtro_actividad

    return out


def generate_signals(df_a, df_b, n_fast, entry_z, stop_z, max_hold, vol_lookback):
    n_fast = int(n_fast)
    max_hold = int(max_hold)

    ind = indicators(df_a, df_b, n_fast, entry_z, stop_z, max_hold, vol_lookback)
    z = ind["z"]
    filtro_actividad = ind["filtro_actividad"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_actividad.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]
        activo = filtro_vals[i]

        if not np.isfinite(zv):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if activo:
                if zv < -entry_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zv > entry_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir = (zv >= 0) or (zv < -stop_z) or (barras_en_posicion >= max_hold)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = (zv <= 0) or (zv > stop_z) or (barras_en_posicion >= max_hold)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto