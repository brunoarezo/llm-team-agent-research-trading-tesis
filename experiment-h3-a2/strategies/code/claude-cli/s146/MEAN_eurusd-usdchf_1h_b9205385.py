import numpy as np
import pandas as pd

PARAM_SPACE = {
    "disloc_n": (3, 24, "int"),
    "calib_n": (100, 1000, "int"),
    "k": (1.0, 4.0, "float"),
    "H": (5, 100, "int"),
}


def _resid(df_a, df_b):
    # r = log(eurusd) + log(usdchf) ~ log(eur/chf) salvo constante
    return np.log(df_a["close"]) + np.log(df_b["close"])


def indicators(df_a, df_b, disloc_n, calib_n, k, H):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"]
    b = df_b.loc[idx, "close"]

    r = np.log(a) + np.log(b)
    dr = r - r.shift(disloc_n)

    # desviación típica de las variaciones de disloc_n barras, calibrada con historia pasada
    dr_std = dr.rolling(calib_n).std()

    # movimiento conjunto del dólar sobre las mismas disloc_n barras (aísla la pata dólar)
    log_a_chg = np.log(a) - np.log(a.shift(disloc_n))
    log_b_chg = np.log(b) - np.log(b.shift(disloc_n))
    usd_move = (log_a_chg - log_b_chg).abs() / 2.0

    umbral = k * dr_std
    dislocacion_abs = dr.abs()

    spread_barato = (dr < -umbral) & (usd_move < dislocacion_abs)
    spread_caro = (dr > umbral) & (usd_move < dislocacion_abs)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["dr"] = dr
    out["dr_std"] = dr_std
    out["usd_move"] = usd_move
    out["umbral"] = umbral
    out["spread_barato"] = spread_barato
    out["spread_caro"] = spread_caro
    return out


def generate_signals(df_a, df_b, disloc_n, calib_n, k, H):
    ind = indicators(df_a, df_b, disloc_n, calib_n, k, H)
    idx = ind.index

    r = ind["r"]
    r_lag = r.shift(disloc_n)

    entradas_largo = ind["spread_barato"].fillna(False)
    entradas_corto = ind["spread_caro"].fillna(False)

    # Nunca a la vez (por construcción son mutuamente excluyentes: dr no puede
    # ser simultáneamente < -umbral y > umbral con umbral >= 0), pero por
    # seguridad forzamos exclusión explícita.
    entradas_corto = entradas_corto & (~entradas_largo)

    n = len(idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0
    r_entrada = np.nan
    objetivo = np.nan

    r_vals = r.values
    r_lag_vals = r_lag.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        r_i = r_vals[i]

        if en_largo:
            barras_en_pos += 1
            recuperado = (not np.isnan(r_i)) and (r_i >= objetivo)
            por_tiempo = barras_en_pos >= H
            if recuperado or por_tiempo:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            recuperado = (not np.isnan(r_i)) and (r_i <= objetivo)
            por_tiempo = barras_en_pos >= H
            if recuperado or por_tiempo:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i] and not np.isnan(r_lag_vals[i]):
                en_largo = True
                barras_en_pos = 0
                r_entrada = r_i
                objetivo = (r_entrada + r_lag_vals[i]) / 2.0
            elif entradas_corto_vals[i] and not np.isnan(r_lag_vals[i]):
                en_corto = True
                barras_en_pos = 0
                r_entrada = r_i
                objetivo = (r_entrada + r_lag_vals[i]) / 2.0

    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    # No permitir entrada y salida simultáneas del mismo lado en la misma barra
    # (evita ambigüedad: si se generó salida en esta barra, la entrada de esta
    # misma barra ya fue consumida por el bucle de estado, así que no debe
    # además marcarse como nueva entrada)
    entradas_largo = entradas_largo & (~salidas_largo) & (~salidas_corto) & (~entradas_corto)
    entradas_corto = entradas_corto & (~salidas_largo) & (~salidas_corto) & (~entradas_largo)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto