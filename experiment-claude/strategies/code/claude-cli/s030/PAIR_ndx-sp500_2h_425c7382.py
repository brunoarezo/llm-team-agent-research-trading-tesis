import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]

    z_prev = z.shift(1)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cruce de umbral desde dentro hacia fuera (no reentrada continua durante deriva)
    cruce_barato = (z < -umbral_z) & ~(z_prev < -umbral_z)
    cruce_caro = (z > umbral_z) & ~(z_prev > umbral_z)

    valido = z.notna() & z_prev.notna()
    cruce_barato = cruce_barato & valido
    cruce_caro = cruce_caro & valido

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    cruce_barato_vals = cruce_barato.values
    cruce_caro_vals = cruce_caro.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            if not np.isnan(zi) and (abs(zi) < umbral_salida or barras_en_posicion >= hold_max):
                sl[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if not np.isnan(zi) and (abs(zi) < umbral_salida or barras_en_posicion >= hold_max):
                sc[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if cruce_barato_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_caro_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto