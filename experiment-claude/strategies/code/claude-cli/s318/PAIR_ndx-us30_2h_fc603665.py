import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_z(df_a, df_b, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b
    media = ratio.rolling(window=z_n, min_periods=z_n).mean()
    sigma = ratio.rolling(window=z_n, min_periods=z_n).std()
    z = (ratio - media) / sigma
    return ratio, media, sigma, z


def indicators(df_a, df_b, z_n, z_in, z_out, vol_mult, hold_max):
    ratio, media, sigma, z = _compute_z(df_a, df_b, z_n)

    vent_filtro = 4 * z_n
    sigma_mediana = sigma.rolling(window=vent_filtro, min_periods=vent_filtro).median()
    filtro_estable = sigma < (vol_mult * sigma_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["sigma_ratio"] = sigma
    out["z"] = z
    out["sigma_mediana"] = sigma_mediana
    out["filtro_estable"] = filtro_estable
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, vol_mult, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, vol_mult, hold_max)
    z = ind["z"]
    filtro_estable = ind["filtro_estable"].fillna(False)

    valido = z.notna() & filtro_estable

    barato = valido & (z < -z_in)
    caro = valido & (z > z_in)
    cierre_zona = z.notna() & (z.abs() < z_out)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = df_a.index
    barato_v = barato.values
    caro_v = caro.values
    cierre_v = cierre_zona.values

    for i in range(n):
        if posicion == 0:
            if barato_v[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_v[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = cierre_v[i] or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto