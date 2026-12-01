import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_tendencia": (150, 1200, "int"),
    "vent_corta": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "act_mult": (0.8, 2.0, "float"),
}


def indicators(df_a, df_b, vent_tendencia, vent_corta, z_entrada, z_stop, act_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    mu_lenta = s.rolling(vent_tendencia, min_periods=vent_tendencia).mean().shift(1)

    d = s - mu_lenta

    sigma = d.rolling(vent_corta, min_periods=vent_corta).std().shift(1)

    z = d / sigma

    vol_a = df_a["volume"]
    media_vol_a = vol_a.rolling(vent_corta, min_periods=vent_corta).mean().shift(1)
    expansion = vol_a / media_vol_a

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mu_lenta"] = mu_lenta
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    out["expansion_actividad"] = expansion
    out["umbral_expansion"] = act_mult
    return out


def generate_signals(df_a, df_b, vent_tendencia, vent_corta, z_entrada, z_stop, act_mult):
    ind = indicators(df_a, df_b, vent_tendencia, vent_corta, z_entrada, z_stop, act_mult)

    z = ind["z"]
    expansion = ind["expansion_actividad"]

    valido = z.notna() & expansion.notna()

    flujo_mecanico = expansion >= act_mult

    entradas_largo = valido & flujo_mecanico & (z <= -z_entrada)
    entradas_corto = valido & flujo_mecanico & (z >= z_entrada)

    z_salida_val = 0.25
    salidas_largo = valido & ((z >= -z_salida_val) | (z <= -z_stop))
    salidas_corto = valido & ((z <= z_salida_val) | (z >= z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto