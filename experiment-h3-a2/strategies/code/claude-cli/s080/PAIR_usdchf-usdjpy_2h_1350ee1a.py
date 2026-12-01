import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)
    ret_spread = spread.diff()
    ret_spread_prev = ret_spread.shift(1)

    # agotamiento: el retorno actual se frena respecto al anterior en valor absoluto
    frenando_baja = ret_spread > ret_spread_prev  # se vuelve menos negativo (o sube)
    frenando_alza = ret_spread < ret_spread_prev  # se vuelve menos positivo (o baja)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["ret_spread"] = ret_spread
    df["ret_spread_prev"] = ret_spread_prev
    df["frenando_baja"] = frenando_baja
    df["frenando_alza"] = frenando_alza
    df["umbral_z"] = umbral_z
    df["umbral_salida"] = umbral_salida
    df["max_barras"] = max_barras
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras)
    z = ind["z"]
    frenando_baja = ind["frenando_baja"]
    frenando_alza = ind["frenando_alza"]

    valido = z.notna() & ind["ret_spread"].notna() & ind["ret_spread_prev"].notna()

    entradas_largo = valido & (z < -umbral_z) & frenando_baja
    entradas_corto = valido & (z > umbral_z) & frenando_alza

    # exclusividad estricta por si algún borde coincide
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salida_por_z = z.abs() < umbral_salida

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    sal_z_vals = salida_por_z.values
    ent_l_vals = entradas_largo.values
    ent_c_vals = entradas_corto.values
    sal_l = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if sal_z_vals[i] or barras_en_pos >= max_barras:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if sal_z_vals[i] or barras_en_pos >= max_barras:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if ent_l_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif ent_c_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sal_l, index=z.index)
    salidas_corto = pd.Series(sal_c, index=z.index)

    # evitar entrada y salida simultáneas de la misma pierna en la misma barra
    entradas_largo = entradas_largo & ~salidas_largo
    entradas_corto = entradas_corto & ~salidas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto