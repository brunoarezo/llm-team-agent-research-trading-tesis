import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_cruce": (0.5, 0.95, "float"),
    "pico_min_rel": (1.5, 3.0, "float"),
    "recencia_pico": (8, 30, "int"),
    "hold_barras": (1, 2, "int"),
}


def _hour_of(df):
    return df.index.hour


def indicators(df, umbral_cruce, pico_min_rel, recencia_pico, hold_barras):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_corta = log_ret.rolling(window=5, min_periods=5).std()
    rv_larga = log_ret.rolling(window=60, min_periods=60).std()

    # Pico previo: maximo de rv_corta en las ultimas recencia_pico barras,
    # SIN incluir la barra actual (solo informacion ya cerrada y previa).
    pico_prev = rv_corta.shift(1).rolling(window=recencia_pico, min_periods=1).max()

    ratio_cruce = rv_corta / rv_larga
    ratio_pico = pico_prev / rv_corta

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv_corta"] = rv_corta
    out["rv_larga"] = rv_larga
    out["ratio_cruce"] = ratio_cruce
    out["pico_prev"] = pico_prev
    out["ratio_pico"] = ratio_pico
    out["hora"] = _hour_of(df)
    return out


def generate_signals(df, umbral_cruce, pico_min_rel, recencia_pico, hold_barras):
    ind = indicators(df, umbral_cruce, pico_min_rel, recencia_pico, hold_barras)
    n = len(df)
    hora = ind["hora"].values

    rv_corta = ind["rv_corta"].values
    rv_larga = ind["rv_larga"].values
    pico_prev = ind["pico_prev"].values

    low = df["low"].values
    close = df["close"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Condicion de entrada evaluada en la barra de las 16:00, con datos
    # cerrados hasta la barra de las 12:00 (es decir, la barra ANTERIOR,
    # que ya esta totalmente cerrada en el momento de decidir la entrada
    # en la apertura de la barra de las 16:00).
    es_candidata = hora == 16

    colapso = np.zeros(n, dtype=bool)
    pico_grande_reciente = np.zeros(n, dtype=bool)

    for i in range(n):
        if not es_candidata[i] or i < 1:
            continue
        # datos cerrados hasta la barra anterior (12:00)
        rvc_prev = rv_corta[i - 1]
        rvl_prev = rv_larga[i - 1]
        pico_prev_val = pico_prev[i - 1]

        if np.isnan(rvc_prev) or np.isnan(rvl_prev) or rvl_prev == 0:
            continue
        if rvc_prev < umbral_cruce * rvl_prev:
            colapso[i] = True
        if not np.isnan(pico_prev_val) and rvc_prev != 0:
            if pico_prev_val >= pico_min_rel * rvc_prev:
                pico_grande_reciente[i] = True

    cond_entrada = es_candidata & colapso & pico_grande_reciente

    en_posicion = False
    barra_entrada_idx = None
    low_entrada = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            # evaluar salida con la barra actual ya cerrada (barra i)
            reexpansion = (not np.isnan(rv_corta[i])) and (not np.isnan(rv_larga[i])) and (rv_corta[i] >= rv_larga[i])
            impulso_fallido = close[i] < low_entrada
            barras_en_posicion += 1
            tope_alcanzado = barras_en_posicion >= hold_barras

            if reexpansion or impulso_fallido or tope_alcanzado:
                # la salida se ejecuta en la apertura de la barra siguiente,
                # salvo que esa barra siguiente sea la de las 00:00, en cuyo
                # caso rueda a la apertura de la barra de 04:00 (sin contar
                # para hold_barras, ya reflejado porque no reevaluamos ahi).
                salida_idx = i + 1
                if salida_idx < n and hora[salida_idx] == 0:
                    salida_idx = i + 2
                if salida_idx < n:
                    exits[salida_idx] = True
                en_posicion = False
                barra_entrada_idx = None
                low_entrada = np.nan
                barras_en_posicion = 0
            continue

        if cond_entrada[i]:
            # entrada en la apertura de la barra actual (16:00)
            entries[i] = True
            en_posicion = True
            barra_entrada_idx = i
            low_entrada = low[i]
            barras_en_posicion = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s