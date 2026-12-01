import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "disp_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, lookback, z_ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(lookback)
    ret_b = log_b - log_b.shift(lookback)

    spread = ret_a - ret_b

    media = spread.rolling(z_ventana).mean()
    desv = spread.rolling(z_ventana).std()

    z = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, z


def _atr_relativo(df, lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(lookback).mean()
    return atr / close


def indicators(df_a, df_b, lookback, z_ventana, z_entry, disp_mult, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, lookback, z_ventana)

    atr_rel_a = _atr_relativo(df_a, lookback)
    atr_rel_b = _atr_relativo(df_b, lookback)

    ratio_disp = atr_rel_a / atr_rel_b.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr_rel_a"] = atr_rel_a
    out["atr_rel_b"] = atr_rel_b
    out["ratio_disp"] = ratio_disp
    return out


def generate_signals(df_a, df_b, lookback, z_ventana, z_entry, disp_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, z_ventana, z_entry, disp_mult, hold_max)
    z = ind["z"]
    ratio_disp = ind["ratio_disp"]

    z_valid = z.notna()
    ratio_valid = ratio_disp.notna()

    # Condición de dispersión: la pata rezagada (la que se queda atrás en el
    # movimiento) muestra un rango relativo claramente mayor que la otra.
    # Cuando el spread está barato (z < -umbral) la pata rezagada es A
    # (A cayó relativamente respecto a B) -> se exige atr_rel_a >= disp_mult * atr_rel_b.
    # Cuando el spread está caro (z > umbral) la pata rezagada es B
    # -> se exige atr_rel_b >= disp_mult * atr_rel_a.
    disp_barato = ratio_disp >= disp_mult
    disp_caro = ratio_disp <= (1.0 / disp_mult)

    entradas_largo = (z < -z_entry) & disp_barato & z_valid & ratio_valid
    entradas_corto = (z > z_entry) & disp_caro & z_valid & ratio_valid

    # Asegurar exclusividad estricta (por construcción ya lo son, pero se
    # refuerza explícitamente ante posibles empates numéricos).
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    z_prev = z.shift(1)

    cruce_a_cero_desde_abajo = (z_prev < 0) & (z >= 0)
    cruce_a_cero_desde_arriba = (z_prev > 0) & (z <= 0)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_largo = 0
    barras_en_corto = 0

    idx = df_a.index
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    cruce_arriba_vals = cruce_a_cero_desde_abajo.values
    cruce_abajo_vals = cruce_a_cero_desde_arriba.values
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_largo += 1
            if cruce_arriba_vals[i] or barras_en_largo >= hold_max:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_largo = 0
        elif en_corto:
            barras_en_corto += 1
            if cruce_abajo_vals[i] or barras_en_corto >= hold_max:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                en_largo = True
                barras_en_largo = 0
            elif entradas_corto_vals[i]:
                en_corto = True
                barras_en_corto = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto