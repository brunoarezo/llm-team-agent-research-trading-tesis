import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_norm": (20, 150, "int"),
    "umbral_z": (0.3, 2.0, "float"),
    "dia_entrada": (0, 4, "int"),
    "hold_bars": (2, 15, "int"),
}


def _spread_zscore(df_a, df_b, ventana_norm):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    norm_a = ret_a.rolling(ventana_norm).sum()
    norm_b = ret_b.rolling(ventana_norm).sum()

    spread = norm_a - norm_b

    media = spread.rolling(ventana_norm).mean()
    desvio = spread.rolling(ventana_norm).std()

    zscore = (spread - media) / desvio.replace(0, np.nan)

    return spread, media, desvio, zscore


def indicators(df_a, df_b, ventana_norm, umbral_z, dia_entrada, hold_bars):
    spread, media, desvio, zscore = _spread_zscore(df_a, df_b, ventana_norm)

    dia_semana = pd.Series(df_a.index.dayofweek, index=df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["dia_semana"] = dia_semana
    return out


def generate_signals(df_a, df_b, ventana_norm, umbral_z, dia_entrada, hold_bars):
    spread, media, desvio, zscore = _spread_zscore(df_a, df_b, ventana_norm)
    dia_semana = pd.Series(df_a.index.dayofweek, index=df_a.index)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.to_numpy()
    dia_vals = dia_semana.to_numpy()

    es_dia = dia_vals == dia_entrada
    z_valid = ~np.isnan(z_vals)

    cond_largo = es_dia & z_valid & (z_vals < -umbral_z)
    cond_corto = es_dia & z_valid & (z_vals > umbral_z)

    en_posicion = 0  # 0 = sin posicion, 1 = largo, -1 = corto
    barras_en_pos = 0
    signo_prev = 0.0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z_i = z_vals[i]
        z_es_valido = not np.isnan(z_i)

        if en_posicion != 0:
            barras_en_pos += 1
            cruzo_cero = False
            if z_es_valido:
                signo_actual = np.sign(z_i)
                if signo_prev != 0.0 and signo_actual != 0.0 and signo_actual != signo_prev:
                    cruzo_cero = True
                if signo_actual != 0.0:
                    signo_prev = signo_actual

            salida_tiempo = barras_en_pos >= hold_bars

            if salida_tiempo or cruzo_cero:
                if en_posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                en_posicion = 0
                barras_en_pos = 0
                signo_prev = 0.0

        if en_posicion == 0:
            if cond_largo[i]:
                entradas_largo_arr[i] = True
                en_posicion = 1
                barras_en_pos = 0
                signo_prev = np.sign(z_i) if z_es_valido else 0.0
            elif cond_corto[i]:
                entradas_corto_arr[i] = True
                en_posicion = -1
                barras_en_pos = 0
                signo_prev = np.sign(z_i) if z_es_valido else 0.0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto