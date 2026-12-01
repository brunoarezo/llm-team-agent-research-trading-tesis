import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (40, 160, "int"),
    "z_in": (1.2, 3.0, "float"),
    "mult_choque": (1.3, 3.0, "float"),
    "hold_max": (6, 40, "int"),
}


def indicators(df_a, df_b, n_z, z_in, mult_choque, hold_max):
    n_z = int(n_z)
    hold_max = int(hold_max)

    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(n_z).mean()
    sigma = log_ratio.rolling(n_z).std()
    z = (log_ratio - media) / sigma.replace(0.0, np.nan)

    rango_rel_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    rango_rel_b = (df_b["high"] - df_b["low"]) / df_b["close"]

    mediana_rango_a = rango_rel_a.rolling(n_z).median()
    mediana_rango_b = rango_rel_b.rolling(n_z).median()

    choque_a = rango_rel_a > (mult_choque * mediana_rango_a)
    choque_b = rango_rel_b > (mult_choque * mediana_rango_b)

    choque_unilateral_a = choque_a & (~choque_b)
    choque_unilateral_b = choque_b & (~choque_a)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["rango_rel_a"] = rango_rel_a
    out["rango_rel_b"] = rango_rel_b
    out["mediana_rango_a"] = mediana_rango_a
    out["mediana_rango_b"] = mediana_rango_b
    out["choque_unilateral_a"] = choque_unilateral_a
    out["choque_unilateral_b"] = choque_unilateral_b
    return out


def generate_signals(df_a, df_b, n_z, z_in, mult_choque, hold_max):
    n_z = int(n_z)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, n_z, z_in, mult_choque, hold_max)
    z = ind["z"]
    choque_unilateral_a = ind["choque_unilateral_a"]
    choque_unilateral_b = ind["choque_unilateral_b"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & choque_unilateral_a.notna() & choque_unilateral_b.notna()

    cond_barata = valido & (z < -z_in) & choque_unilateral_a & (~choque_unilateral_b)
    cond_cara = valido & (z > z_in) & choque_unilateral_b & (~choque_unilateral_a)

    z_vals = z.values
    cond_barata_vals = cond_barata.values
    cond_cara_vals = cond_cara.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_valido_i = not np.isnan(zi) if zi is not None else False
        try:
            z_valido_i = not np.isnan(zi)
        except TypeError:
            z_valido_i = False

        if posicion == 0:
            if cond_barata_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_cara_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            reversion = z_valido_i and (zi >= 0.0)
            tiempo_agotado = barras_en_pos >= hold_max
            if reversion or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            reversion = z_valido_i and (zi <= 0.0)
            tiempo_agotado = barras_en_pos >= hold_max
            if reversion or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto