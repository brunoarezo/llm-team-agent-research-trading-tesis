import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 160, "int"),
    "k_desvio": (1.2, 3.5, "float"),
    "k_stop": (3.0, 7.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _spread_mediana_mad(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    spread = spread.loc[df_a.index.intersection(df_b.index)]

    mediana = spread.rolling(ventana, min_periods=ventana).median()
    abs_dev = (spread - mediana).abs()
    mad = abs_dev.rolling(ventana, min_periods=ventana).mean()

    return spread, mediana, mad


def indicators(df_a, df_b, ventana, k_desvio, k_stop, hold_max):
    spread, mediana, mad = _spread_mediana_mad(df_a, df_b, ventana)

    desvio = spread - mediana
    mad_seguro = mad.replace(0, np.nan)
    desvio_norm = desvio / mad_seguro
    desvio_abs_norm = desvio_norm.abs()
    desvio_abs_norm_prev = desvio_abs_norm.shift(1)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mediana"] = mediana
    out["mad"] = mad
    out["desvio"] = desvio
    out["desvio_norm"] = desvio_norm
    out["desvio_abs_norm"] = desvio_abs_norm
    out["desvio_abs_norm_prev"] = desvio_abs_norm_prev
    out["estabilizando"] = desvio_abs_norm <= desvio_abs_norm_prev

    return out


def generate_signals(df_a, df_b, ventana, k_desvio, k_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, k_desvio, k_stop, hold_max)

    desvio_norm = ind["desvio_norm"]
    estabilizando = ind["estabilizando"].fillna(False)

    valido = desvio_norm.notna() & ind["desvio_abs_norm_prev"].notna()

    barato = valido & (desvio_norm <= -k_desvio) & estabilizando
    caro = valido & (desvio_norm >= k_desvio) & estabilizando

    # Cruce de la mediana: cambio de signo del desvío respecto a la barra previa
    signo = np.sign(desvio_norm)
    signo_prev = signo.shift(1)
    cruce_mediana = valido & (signo_prev != 0) & (signo != signo_prev) & signo_prev.notna() & signo.notna()

    stop_largo = valido & (desvio_norm <= -k_stop)
    stop_corto = valido & (desvio_norm >= k_stop)

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = ind.index
    barato_arr = barato.values
    caro_arr = caro.values
    cruce_arr = cruce_mediana.values
    stop_l_arr = stop_largo.values
    stop_c_arr = stop_corto.values

    for i in range(n):
        salio_largo = False
        salio_corto = False

        if en_largo:
            barras_en_pos += 1
            if cruce_arr[i] or stop_l_arr[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                salio_largo = True
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruce_arr[i] or stop_c_arr[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                salio_corto = True
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if barato_arr[i] and not salio_largo and not salio_corto:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_arr[i] and not salio_largo and not salio_corto:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto