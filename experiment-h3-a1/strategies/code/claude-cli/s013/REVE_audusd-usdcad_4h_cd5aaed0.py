import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 120, "int"),
    "ventana_banda": (250, 800, "int"),
    "percentil_entrada": (5.0, 20.0, "float"),
    "barras_max": (15, 60, "int"),
}


def _construir_spread(df_a, df_b, ventana):
    # Retorno acumulado normalizado de audusd (dólar débil = alza de audusd)
    ret_a = df_a["close"].pct_change()
    ret_a_acum = ret_a.rolling(ventana, min_periods=ventana).sum()

    # Retorno acumulado normalizado de la inversa de usdcad
    # (dólar débil visto desde cad => alza de 1/usdcad => -retorno de usdcad)
    ret_b = df_b["close"].pct_change()
    ret_b_acum = (-ret_b).rolling(ventana, min_periods=ventana).sum()

    spread = ret_a_acum - ret_b_acum
    return spread


def indicators(df_a, df_b, ventana, ventana_banda, percentil_entrada, barras_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread = _construir_spread(df_a, df_b, ventana)

    min_periodos_banda = max(int(ventana_banda * 0.5), ventana)
    p_bajo = spread.rolling(ventana_banda, min_periods=min_periodos_banda).quantile(
        percentil_entrada / 100.0
    )
    p_alto = spread.rolling(ventana_banda, min_periods=min_periodos_banda).quantile(
        1.0 - percentil_entrada / 100.0
    )
    p_medio = spread.rolling(ventana_banda, min_periods=min_periodos_banda).quantile(0.5)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["percentil_bajo"] = p_bajo
    out["percentil_alto"] = p_alto
    out["percentil_medio"] = p_medio
    return out


def generate_signals(df_a, df_b, ventana, ventana_banda, percentil_entrada, barras_max):
    ind = indicators(df_a, df_b, ventana, ventana_banda, percentil_entrada, barras_max)
    idx = ind.index

    spread = ind["spread"]
    p_bajo = ind["percentil_bajo"]
    p_alto = ind["percentil_alto"]
    p_medio = ind["percentil_medio"]

    valido = spread.notna() & p_bajo.notna() & p_alto.notna() & p_medio.notna()

    cond_barato = valido & (spread < p_bajo)
    cond_caro = valido & (spread > p_alto)
    cond_vuelta_medio_largo = valido & (spread >= p_medio)
    cond_vuelta_medio_corto = valido & (spread <= p_medio)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    cb = cond_barato.to_numpy()
    cc = cond_caro.to_numpy()
    cvl = cond_vuelta_medio_largo.to_numpy()
    cvc = cond_vuelta_medio_corto.to_numpy()
    val = valido.to_numpy()

    e_l = np.zeros(len(idx), dtype=bool)
    s_l = np.zeros(len(idx), dtype=bool)
    e_c = np.zeros(len(idx), dtype=bool)
    s_c = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not val[i]:
            continue

        if en_largo:
            barras_en_pos += 1
            if cvl[i] or barras_en_pos >= barras_max:
                s_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cvc[i] or barras_en_pos >= barras_max:
                s_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if cb[i]:
                e_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cc[i]:
                e_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(e_l, index=idx)
    salidas_largo = pd.Series(s_l, index=idx)
    entradas_corto = pd.Series(e_c, index=idx)
    salidas_corto = pd.Series(s_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto