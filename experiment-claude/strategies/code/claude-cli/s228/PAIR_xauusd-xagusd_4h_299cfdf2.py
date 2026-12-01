import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_n": (60, 400, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.2, 1.2, "float"),
    "hold_max": (10, 120, "int"),
    "vol_pct": (0.60, 0.95, "float"),
}


def _compute_core(df_a, df_b, ancla_n):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    ancla = log_ratio.rolling(ancla_n, min_periods=ancla_n).mean()
    residuo = log_ratio - ancla
    sigma = residuo.rolling(ancla_n, min_periods=ancla_n).std()
    z = residuo / sigma
    return log_ratio, ancla, residuo, sigma, z


def indicators(df_a, df_b, ancla_n, z_entrada, z_salida, hold_max, vol_pct):
    log_ratio, ancla, residuo, sigma, z = _compute_core(df_a, df_b, ancla_n)

    # percentil móvil de la desviación típica sobre las últimas 250 barras,
    # calculado solo con datos pasados (sin centrar, sin mirar al futuro)
    sigma_pct = sigma.rolling(250, min_periods=ancla_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["ancla"] = ancla
    out["residuo"] = residuo
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_percentil"] = sigma_pct
    return out


def generate_signals(df_a, df_b, ancla_n, z_entrada, z_salida, hold_max, vol_pct):
    log_ratio, ancla, residuo, sigma, z = _compute_core(df_a, df_b, ancla_n)

    sigma_pct = sigma.rolling(250, min_periods=ancla_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    valido = z.notna() & sigma_pct.notna()
    regimen_estable = sigma_pct < vol_pct

    cond_entrada_largo = valido & regimen_estable & (z < -z_entrada)
    cond_entrada_corto = valido & regimen_estable & (z > z_entrada)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    ent_largo_vals = cond_entrada_largo.values
    ent_corto_vals = cond_entrada_corto.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if ent_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ent_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto