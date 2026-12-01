import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 250, "int"),
    "z_entrada": (1.5, 3.0, "float"),
    "z_salida": (0.2, 1.0, "float"),
    "max_barras": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    percentil_30_desv = desv.rolling(window=250, min_periods=250).quantile(0.30)
    filtro_amplitud = desv > percentil_30_desv

    out = pd.DataFrame(index=df_a.index)
    out["spread_log"] = r
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    out["percentil_30_desv"] = percentil_30_desv
    out["filtro_amplitud"] = filtro_amplitud
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, max_barras)
    z = ind["z_score"]
    filtro_amplitud = ind["filtro_amplitud"].fillna(False)

    z_prev = z.shift(1)

    valido = z.notna() & z_prev.notna()

    cruce_abajo = valido & (z_prev >= -z_entrada) & (z < -z_entrada)
    cruce_arriba = valido & (z_prev <= z_entrada) & (z > z_entrada)

    entradas_largo = cruce_abajo & filtro_amplitud
    entradas_corto = cruce_arriba & filtro_amplitud

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    abs_z = z.abs()

    en_largo = False
    barras_en_largo = 0
    en_corto = False
    barras_en_corto = 0

    idx = z.index
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    abs_z_vals = abs_z.values
    z_notna = z.notna().values

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)
    entradas_largo_out = np.zeros(n, dtype=bool)
    entradas_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        quiere_largo = bool(entradas_largo_vals[i])
        quiere_corto = bool(entradas_corto_vals[i])

        if en_largo:
            barras_en_largo += 1
            cond_reversion = z_notna[i] and abs_z_vals[i] < z_salida
            cond_tiempo = barras_en_largo >= max_barras
            if cond_reversion or cond_tiempo:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_largo = 0

        if en_corto:
            barras_en_corto += 1
            cond_reversion = z_notna[i] and abs_z_vals[i] < z_salida
            cond_tiempo = barras_en_corto >= max_barras
            if cond_reversion or cond_tiempo:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and not en_corto:
            if quiere_largo and not quiere_corto:
                entradas_largo_out[i] = True
                en_largo = True
                barras_en_largo = 0
            elif quiere_corto and not quiere_largo:
                entradas_corto_out[i] = True
                en_corto = True
                barras_en_corto = 0

    entradas_largo_final = pd.Series(entradas_largo_out, index=idx)
    salidas_largo_final = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto_final = pd.Series(entradas_corto_out, index=idx)
    salidas_corto_final = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final