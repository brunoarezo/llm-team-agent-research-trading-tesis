import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 250, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "act_min": (1.0, 3.0, "float"),
    "asim_min": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, act_min, asim_min):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index)
    vol_a = df_a["volume"].reindex(close_a.index)
    vol_b = df_b["volume"].reindex(close_a.index)

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    desv_valida = desv.where(desv > 0)
    z = (s - media) / desv_valida

    media_vol_a = vol_a.rolling(window=ventana, min_periods=ventana).mean()
    media_vol_b = vol_b.rolling(window=ventana, min_periods=ventana).mean()
    a_e = vol_a / media_vol_a.replace(0, np.nan)
    a_g = vol_b / media_vol_b.replace(0, np.nan)

    actividad_max = pd.concat([a_e, a_g], axis=1).max(axis=1)
    asimetria = (a_e - a_g).abs()

    out = pd.DataFrame(index=close_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["actividad_eurusd"] = a_e
    out["actividad_gbpusd"] = a_g
    out["actividad_max"] = actividad_max
    out["asimetria"] = asimetria
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, act_min, asim_min):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, act_min, asim_min)
    z = ind["z"]
    actividad_max = ind["actividad_max"]
    asimetria = ind["asimetria"]

    valido = z.notna() & actividad_max.notna() & asimetria.notna()

    condicion_actividad = valido & (actividad_max > act_min) & (asimetria > asim_min)

    entradas_largo = valido & (z < -z_in) & condicion_actividad
    entradas_corto = valido & (z > z_in) & condicion_actividad

    reversion = valido & (z.abs() < z_out)
    salidas_largo = reversion & (z <= 0) & ~entradas_largo & ~entradas_corto
    salidas_corto = reversion & (z > 0) & ~entradas_largo & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto