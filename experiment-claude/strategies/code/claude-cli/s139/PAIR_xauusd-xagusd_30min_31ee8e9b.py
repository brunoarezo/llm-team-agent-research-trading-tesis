import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_amp": (0.5, 4.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, min_amp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(window=lookback, min_periods=lookback).mean()
    desv = r.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (r - media) / desv.replace(0.0, np.nan)

    residuo = r - media
    amplitud_abs = residuo.abs()

    # Coste estimado de doble cruce: aproximado con la volatilidad de barra a barra
    # de cada pata (spread bid/ask proxy vía rango intrabarra normalizado).
    ret_a = np.log(df_a["close"]).diff().abs()
    ret_b = np.log(df_b["close"]).diff().abs()
    coste_barra = (ret_a + ret_b).rolling(window=lookback, min_periods=lookback).mean()

    umbral_amp = min_amp * coste_barra

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["residuo"] = residuo
    out["amplitud_abs"] = amplitud_abs
    out["coste_barra"] = coste_barra
    out["umbral_amp"] = umbral_amp

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, min_amp, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, min_amp, hold_max)

    z = ind["z"]
    amplitud_abs = ind["amplitud_abs"]
    umbral_amp = ind["umbral_amp"]

    valido = z.notna() & umbral_amp.notna()

    amp_suficiente = amplitud_abs > umbral_amp

    cond_barato = valido & (z < -entry_z) & amp_suficiente
    cond_caro = valido & (z > entry_z) & amp_suficiente

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values
    valido_vals = valido.values

    for i in range(n):
        zi = z_vals[i]
        v = valido_vals[i]

        if posicion == 0:
            if v and cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif v and cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir_por_z = v and (not math.isnan(zi)) and (zi > -exit_z)
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_z or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_por_z = v and (not math.isnan(zi)) and (zi < exit_z)
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_z or salir_por_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto