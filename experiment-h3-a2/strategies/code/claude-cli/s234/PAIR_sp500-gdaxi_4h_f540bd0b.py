import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv
    z_abs = z.abs()
    z_abs_prev = z_abs.shift(1)
    ampliandose = z_abs > z_abs_prev

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_abs"] = z_abs
    out["z_abs_prev"] = z_abs_prev
    out["ampliandose"] = ampliandose
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    ampliandose = ind["ampliandose"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    cond_entrada_largo = z_valid & (z < -umbral_z) & ampliandose.fillna(False)
    cond_entrada_corto = z_valid & (z > umbral_z) & ampliandose.fillna(False)

    cond_salida_largo_z = z_valid & (z > -umbral_salida)
    cond_salida_corto_z = z_valid & (z < umbral_salida)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.to_numpy()
    ampliandose_vals = ampliandose.fillna(False).to_numpy()
    valid_vals = z_valid.to_numpy()

    ent_l = np.zeros(len(idx), dtype=bool)
    sal_l = np.zeros(len(idx), dtype=bool)
    ent_c = np.zeros(len(idx), dtype=bool)
    sal_c = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        ampl = ampliandose_vals[i]

        if en_largo:
            barras_en_pos += 1
            if (zi > -umbral_salida) or (barras_en_pos >= hold_max):
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if (zi < umbral_salida) or (barras_en_pos >= hold_max):
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if zi < -umbral_z and ampl:
                ent_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > umbral_z and ampl:
                ent_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto