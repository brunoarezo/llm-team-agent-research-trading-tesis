import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ancla": (60, 240, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "disloc_k": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, n_ancla, z_entrada, disloc_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media_ancla = log_ratio.rolling(window=n_ancla, min_periods=n_ancla).mean()
    std_ancla = log_ratio.rolling(window=n_ancla, min_periods=n_ancla).std()

    z_score = (log_ratio - media_ancla) / std_ancla

    delta_barra = log_ratio.diff()
    std_disloc = delta_barra.rolling(window=20, min_periods=20).std()
    disloc_z = delta_barra / std_disloc

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_ancla"] = media_ancla
    out["std_ancla"] = std_ancla
    out["z_score"] = z_score
    out["delta_barra"] = delta_barra
    out["std_disloc"] = std_disloc
    out["disloc_z"] = disloc_z

    return out


def generate_signals(df_a, df_b, n_ancla, z_entrada, disloc_k, hold_max):
    ind = indicators(df_a, df_b, n_ancla, z_entrada, disloc_k, hold_max)

    log_ratio = ind["log_ratio"]
    media_ancla = ind["media_ancla"]
    z_score = ind["z_score"]
    disloc_z = ind["disloc_z"]

    valido = z_score.notna() & disloc_z.notna()

    spread_barato = valido & (z_score < -z_entrada) & (disloc_z < -disloc_k)
    spread_caro = valido & (z_score > z_entrada) & (disloc_z > disloc_k)

    cruce_media = (
        ((log_ratio.shift(1) < media_ancla.shift(1)) & (log_ratio >= media_ancla))
        | ((log_ratio.shift(1) > media_ancla.shift(1)) & (log_ratio <= media_ancla))
    ) & log_ratio.notna() & media_ancla.notna()

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    idx = df_a.index

    for i in range(n):
        barato_i = bool(spread_barato.iloc[i])
        caro_i = bool(spread_caro.iloc[i])
        cruce_i = bool(cruce_media.iloc[i])

        if posicion == 0:
            if barato_i and not caro_i:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_i and not barato_i:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if cruce_i or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cruce_i or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto