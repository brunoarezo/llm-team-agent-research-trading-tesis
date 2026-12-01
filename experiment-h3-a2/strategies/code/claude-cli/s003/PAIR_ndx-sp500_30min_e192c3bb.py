import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_retorno": (5, 30, "int"),
    "ventana_vol": (50, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_max": (10, 40, "int"),
}


def _spread_normalizado(df_a, df_b, k_retorno, ventana_vol):
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    ret_1_a = log_close_a.diff()
    ret_1_b = log_close_b.diff()

    ret_acum_a = log_close_a - log_close_a.shift(k_retorno)
    ret_acum_b = log_close_b - log_close_b.shift(k_retorno)

    vol_a = ret_1_a.rolling(ventana_vol).std()
    vol_b = ret_1_b.rolling(ventana_vol).std()

    norm_a = ret_acum_a / vol_a
    norm_b = ret_acum_b / vol_b

    spread = norm_b - norm_a  # ndx menos sp500 (b=ndx, a=sp500 según orden de instrumentos)

    return norm_a, norm_b, spread


def indicators(df_a, df_b, k_retorno, ventana_vol, umbral_z, barras_max):
    norm_a, norm_b, spread = _spread_normalizado(df_a, df_b, k_retorno, ventana_vol)

    media_spread = spread.rolling(ventana_vol).mean()
    std_spread = spread.rolling(ventana_vol).std()
    z_score = (spread - media_spread) / std_spread

    out = pd.DataFrame(index=df_a.index)
    out["retorno_norm_a"] = norm_a
    out["retorno_norm_b"] = norm_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["std_spread"] = std_spread
    out["z_score"] = z_score
    out["umbral_pos"] = umbral_z
    out["umbral_neg"] = -umbral_z

    return out


def generate_signals(df_a, df_b, k_retorno, ventana_vol, umbral_z, barras_max):
    ind = indicators(df_a, df_b, k_retorno, ventana_vol, umbral_z, barras_max)
    spread = ind["spread"]

    spread_valido = spread.notna()

    spread_prev = spread.shift(1)

    cruza_arriba_cero = spread_valido & spread_prev.notna() & (spread_prev < 0) & (spread >= 0)
    cruza_abajo_cero = spread_valido & spread_prev.notna() & (spread_prev > 0) & (spread <= 0)

    entradas_largo = spread_valido & (spread < -umbral_z)
    entradas_corto = spread_valido & (spread > umbral_z)

    salidas_largo_signal = cruza_arriba_cero.copy()
    salidas_corto_signal = cruza_abajo_cero.copy()

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)
    entradas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    salidas_largo_vals = salidas_largo_signal.values
    salidas_corto_vals = salidas_corto_signal.values

    entradas_largo_out = np.zeros(n, dtype=bool)
    entradas_corto_out = np.zeros(n, dtype=bool)
    salidas_largo_out = np.zeros(n, dtype=bool)
    salidas_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= barras_max
            if salidas_largo_vals[i] or salir_por_tiempo:
                salidas_largo_out[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= barras_max
            if salidas_corto_vals[i] or salir_por_tiempo:
                salidas_corto_out[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                entradas_largo_out[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                entradas_corto_out[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(entradas_largo_out, index=idx)
    entradas_corto_final = pd.Series(entradas_corto_out, index=idx)
    salidas_largo = pd.Series(salidas_largo_out, index=idx)
    salidas_corto = pd.Series(salidas_corto_out, index=idx)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto