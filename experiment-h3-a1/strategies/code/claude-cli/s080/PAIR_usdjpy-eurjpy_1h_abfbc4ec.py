import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    hora_utc = pd.Series(df_a.index.hour, index=df_a.index)
    ventana_asia = (hora_utc >= 0) & (hora_utc <= 6)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ventana_asia"] = ventana_asia

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"]
    ventana_asia = ind["ventana_asia"]

    z_prev = z.shift(1)
    asia_prev = ventana_asia.shift(1).fillna(False).astype(bool)

    valid = z_prev.notna()

    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    barato = valid & asia_prev & (z_prev < -umbral_entrada)
    caro = valid & asia_prev & (z_prev > umbral_entrada)

    entradas_largo = barato & (~caro)
    entradas_corto = caro & (~barato)

    reversion = valid & (z_prev.abs() < umbral_salida)

    salidas_largo = reversion
    salidas_corto = reversion

    n = len(df_a)
    barras_desde_entrada_largo = np.full(n, np.nan)
    barras_desde_entrada_corto = np.full(n, np.nan)

    contador_largo = np.nan
    contador_corto = np.nan

    el = entradas_largo.to_numpy()
    ec = entradas_corto.to_numpy()
    sl = salidas_largo.to_numpy()
    sc = salidas_corto.to_numpy()

    salidas_largo_hold = np.zeros(n, dtype=bool)
    salidas_corto_hold = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_largo = 0
    barras_en_corto = 0

    for i in range(n):
        if en_largo:
            barras_en_largo += 1
            if barras_en_largo >= hold_max:
                salidas_largo_hold[i] = True
                en_largo = False
                barras_en_largo = 0
        if en_corto:
            barras_en_corto += 1
            if barras_en_corto >= hold_max:
                salidas_corto_hold[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and el[i] and not en_corto:
            en_largo = True
            barras_en_largo = 0
        if not en_corto and ec[i] and not en_largo:
            en_corto = True
            barras_en_corto = 0

        if en_largo and sl[i]:
            en_largo = False
            barras_en_largo = 0
        if en_corto and sc[i]:
            en_corto = False
            barras_en_corto = 0

    salidas_largo_final = salidas_largo | pd.Series(salidas_largo_hold, index=df_a.index)
    salidas_corto_final = salidas_corto | pd.Series(salidas_corto_hold, index=df_a.index)

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_largo_final = salidas_largo_final.fillna(False).astype(bool)
    salidas_corto_final = salidas_corto_final.fillna(False).astype(bool)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & (~conflicto)
    entradas_corto = entradas_corto & (~conflicto)

    return entradas_largo, salidas_largo_final, entradas_corto, salidas_corto_final