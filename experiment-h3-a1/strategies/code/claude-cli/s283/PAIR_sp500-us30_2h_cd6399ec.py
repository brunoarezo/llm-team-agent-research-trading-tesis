import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = (log_a - log_b).reindex(close_a.index)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    desv_q10 = desv.rolling(window=500, min_periods=50).quantile(0.1)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_q10"] = desv_q10

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max)
    z = ind["z"]
    desv = ind["desv"]
    desv_q10 = ind["desv_q10"]

    valido = desv.notna() & desv_q10.notna() & (desv > desv_q10)

    entradas_largo = valido & (z < -z_in)
    entradas_corto = valido & (z > z_in)

    index = z.index
    n = len(index)

    salidas_largo = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    en_largo_final = pd.Series(False, index=index)
    en_corto_final = pd.Series(False, index=index)

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    resultado_entradas_largo = np.zeros(n, dtype=bool)
    resultado_entradas_corto = np.zeros(n, dtype=bool)
    resultado_salidas_largo = np.zeros(n, dtype=bool)
    resultado_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        salir_por_reversion = (not np.isnan(zi)) and (abs(zi) < z_out)

        if en_largo:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                resultado_salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                resultado_salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                resultado_entradas_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                resultado_entradas_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(resultado_entradas_largo, index=index)
    entradas_corto_final = pd.Series(resultado_entradas_corto, index=index)
    salidas_largo_final = pd.Series(resultado_salidas_largo, index=index)
    salidas_corto_final = pd.Series(resultado_salidas_corto, index=index)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final