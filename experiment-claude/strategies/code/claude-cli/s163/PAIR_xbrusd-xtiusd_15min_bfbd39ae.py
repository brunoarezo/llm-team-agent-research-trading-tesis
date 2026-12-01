import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (10, 80, "int"),
    "z_in": (1.2, 3.5, "float"),
    "z_out": (0.1, 1.2, "float"),
    "tick_mult": (1.1, 3.0, "float"),
    "hold_max": (4, 60, "int"),
}


def _residuo(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    log_a = np.log(close_a)
    log_b = np.log(close_b)
    idx = log_a.index.union(log_b.index)
    log_a = log_a.reindex(idx).ffill()
    log_b = log_b.reindex(idx).ffill()
    r = log_a - log_b
    return r, idx


def _actividad(df_a, df_b, idx, n_z):
    vol_a = df_a["volume"].astype(float).reindex(idx).ffill().fillna(0.0)
    vol_b = df_b["volume"].astype(float).reindex(idx).ffill().fillna(0.0)
    tics = vol_a + vol_b
    tics_media = tics.rolling(window=n_z, min_periods=n_z).mean()
    return tics, tics_media


def indicators(df_a, df_b, n_z, z_in, z_out, tick_mult, hold_max):
    r, idx = _residuo(df_a, df_b)

    media_r = r.rolling(window=n_z, min_periods=n_z).mean()
    desv_r = r.rolling(window=n_z, min_periods=n_z).std(ddof=0)
    z = (r - media_r) / desv_r.replace(0.0, np.nan)

    tics, tics_media = _actividad(df_a, df_b, idx, n_z)
    ratio_actividad = tics / tics_media.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_a"] = np.log(df_a["close"].astype(float).reindex(idx).ffill())
    out["log_b"] = np.log(df_b["close"].astype(float).reindex(idx).ffill())
    out["residuo"] = r
    out["media_residuo"] = media_r
    out["desv_residuo"] = desv_r
    out["z"] = z
    out["tics"] = tics
    out["tics_media"] = tics_media
    out["ratio_actividad"] = ratio_actividad

    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, tick_mult, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, tick_mult, hold_max)
    idx = ind.index
    z = ind["z"]
    ratio_actividad = ind["ratio_actividad"]

    valido = z.notna() & ratio_actividad.notna()
    flujo_info = ratio_actividad >= tick_mult

    cond_barato = valido & flujo_info & (z < -z_in)
    cond_caro = valido & flujo_info & (z > z_in)
    cond_salida_z = valido & (z.abs() <= z_out)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        ts = idx[i]

        if posicion == 1:
            barras_en_posicion += 1
            salir = bool(cond_salida_z.iloc[i]) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        elif posicion == -1:
            barras_en_posicion += 1
            salir = bool(cond_salida_z.iloc[i]) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        if posicion == 0:
            if bool(cond_barato.iloc[i]):
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif bool(cond_caro.iloc[i]):
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto