import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 400, "int"),
    "banda_usd": (0.30, 2.50, "float"),
    "banda_salida_frac": (0.15, 0.60, "float"),
    "barras_max": (10, 60, "int"),
}


def _compute_spread_median(df_a, df_b, ventana):
    spread = df_a["close"] - df_b["close"]
    ancla = spread.rolling(ventana, min_periods=ventana).median().shift(1)
    return spread, ancla


def indicators(df_a, df_b, ventana, banda_usd, banda_salida_frac, barras_max):
    spread, ancla = _compute_spread_median(df_a, df_b, ventana)

    banda_interior = banda_usd * banda_salida_frac

    banda_sup = ancla + banda_usd
    banda_inf = ancla - banda_usd
    banda_int_sup = ancla + banda_interior
    banda_int_inf = ancla - banda_interior
    distancia = spread - ancla

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["ancla_mediana"] = ancla
    out["banda_sup"] = banda_sup
    out["banda_inf"] = banda_inf
    out["banda_int_sup"] = banda_int_sup
    out["banda_int_inf"] = banda_int_inf
    out["distancia"] = distancia
    return out


def generate_signals(df_a, df_b, ventana, banda_usd, banda_salida_frac, barras_max):
    ind = indicators(df_a, df_b, ventana, banda_usd, banda_salida_frac, barras_max)

    spread = ind["spread"]
    ancla = ind["ancla_mediana"]
    banda_sup = ind["banda_sup"]
    banda_inf = ind["banda_inf"]
    banda_int_sup = ind["banda_int_sup"]
    banda_int_inf = ind["banda_int_inf"]

    valido = ancla.notna()

    # Entradas: el spread se aleja del ancla más allá de la banda absoluta.
    entradas_largo = valido & (spread < banda_inf)
    entradas_corto = valido & (spread > banda_sup)

    n = len(spread)
    salidas_largo = pd.Series(False, index=spread.index)
    salidas_corto = pd.Series(False, index=spread.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    spread_vals = spread.to_numpy()
    banda_int_sup_vals = banda_int_sup.to_numpy()
    banda_int_inf_vals = banda_int_inf.to_numpy()
    entradas_largo_vals = entradas_largo.to_numpy()
    entradas_corto_vals = entradas_corto.to_numpy()
    valido_vals = valido.to_numpy()

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        s = spread_vals[i]
        v = valido_vals[i]

        if en_largo:
            barras_en_pos += 1
            reverte = v and s >= banda_int_inf_vals[i]
            por_tiempo = barras_en_pos >= barras_max
            if reverte or por_tiempo:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            reverte = v and s <= banda_int_sup_vals[i]
            por_tiempo = barras_en_pos >= barras_max
            if reverte or por_tiempo:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_final, index=spread.index)
    entradas_corto = pd.Series(entradas_corto_final, index=spread.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=spread.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=spread.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto