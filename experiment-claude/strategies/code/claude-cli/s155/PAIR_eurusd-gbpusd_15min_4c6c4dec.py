import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "k": (1.0, 4.0, "float"),
    "fijacion_min": (5, 60, "int"),
    "rev": (0.2, 1.0, "float"),
    "hold_max": (2, 20, "int"),
}


def _en_ventana_fijacion(index, fijacion_min):
    minutos_desde_medianoche = index.hour * 60 + index.minute
    m = fijacion_min

    def en_bloque(fin_min):
        inicio = (fin_min - m) % (24 * 60)
        if inicio < fin_min:
            return (minutos_desde_medianoche > inicio) & (minutos_desde_medianoche <= fin_min)
        else:
            return (minutos_desde_medianoche > inicio) | (minutos_desde_medianoche <= fin_min)

    fin_11 = 11 * 60
    fin_16 = 16 * 60
    return en_bloque(fin_11) | en_bloque(fin_16)


def indicators(df_a, df_b, vol_n, k, fijacion_min, rev, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a) - np.log(close_a.shift(1))
    ret_b = np.log(close_b) - np.log(close_b.shift(1))

    d = ret_a - ret_b
    s = d.rolling(window=vol_n, min_periods=vol_n).std().shift(1)

    ventana = pd.Series(
        _en_ventana_fijacion(d.index, fijacion_min), index=d.index
    )

    umbral_sup = k * s
    umbral_inf = -k * s

    out = pd.DataFrame(index=d.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["s"] = s
    out["en_ventana_fijacion"] = ventana
    out["umbral_sup"] = umbral_sup
    out["umbral_inf"] = umbral_inf
    return out


def generate_signals(df_a, df_b, vol_n, k, fijacion_min, rev, hold_max):
    ind = indicators(df_a, df_b, vol_n, k, fijacion_min, rev, hold_max)
    d = ind["d"]
    s = ind["s"]
    ventana = ind["en_ventana_fijacion"]

    n = len(d)
    idx = d.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = ventana & d.notna() & s.notna()

    cond_barato = valido & (d <= -k * s)
    cond_caro = valido & (d >= k * s)

    d_vals = d.to_numpy()
    cond_barato_vals = cond_barato.to_numpy()
    cond_caro_vals = cond_caro.to_numpy()

    en_largo = False
    en_corto = False
    d_entrada = 0.0
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        di = d_vals[i]

        if en_largo:
            barras_en_pos += 1
            di_valido = not np.isnan(di)
            revertido = di_valido and (di >= rev * abs(d_entrada))
            expirado = barras_en_pos >= hold_max
            if revertido or expirado:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            di_valido = not np.isnan(di)
            revertido = di_valido and (di <= -rev * abs(d_entrada))
            expirado = barras_en_pos >= hold_max
            if revertido or expirado:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if cond_barato_vals[i]:
                el[i] = True
                en_largo = True
                d_entrada = di
                barras_en_pos = 0
            elif cond_caro_vals[i]:
                ec[i] = True
                en_corto = True
                d_entrada = di
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto