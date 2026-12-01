import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_n": (60, 400, "int"),
    "vol_n": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "drift_max": (0.3, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ancla_n, vol_n, z_entry, drift_max, hold_max):
    spread = df_a["close"] - df_b["close"]
    ancla = spread.rolling(ancla_n, min_periods=ancla_n).mean()
    d = spread - ancla
    sigma = d.rolling(vol_n, min_periods=vol_n).std()

    medio = ancla_n // 2
    ancla_prev = ancla.shift(medio)
    drift = (ancla - ancla_prev).abs()

    sigma_safe = sigma.replace(0, np.nan)
    z = d / sigma_safe
    regimen_estable = drift < (drift_max * sigma_safe)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["ancla"] = ancla
    out["desviacion"] = d
    out["sigma"] = sigma
    out["drift"] = drift
    out["z"] = z
    out["regimen_estable"] = regimen_estable
    return out


def generate_signals(df_a, df_b, ancla_n, vol_n, z_entry, drift_max, hold_max):
    ind = indicators(df_a, df_b, ancla_n, vol_n, z_entry, drift_max, hold_max)
    d = ind["desviacion"]
    z = ind["z"]
    regimen_estable = ind["regimen_estable"].fillna(False)

    valido = d.notna() & z.notna()

    barato = valido & regimen_estable & (z < -z_entry)
    caro = valido & regimen_estable & (z > z_entry)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    d_vals = d.values
    barato_vals = barato.values
    caro_vals = caro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        d_actual = d_vals[i]
        cruzo_cero = False
        if not np.isnan(d_actual):
            if posicion == 1 and d_actual >= 0:
                cruzo_cero = True
            elif posicion == -1 and d_actual <= 0:
                cruzo_cero = True

        if posicion != 0:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= hold_max
            if cruzo_cero or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto