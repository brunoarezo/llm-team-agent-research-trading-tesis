import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _true_range_log(df):
    prev_close = df["close"].shift(1)
    hl = np.log(df["high"]) - np.log(df["low"])
    hc = (np.log(df["high"]) - np.log(prev_close)).abs()
    lc = (np.log(df["low"]) - np.log(prev_close)).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    std_a = ret_a.rolling(ventana).std()
    std_b = ret_b.rolling(ventana).std()
    beta = (std_a / std_b).replace([np.inf, -np.inf], np.nan)

    spread = log_a - beta * log_b

    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    zscore = (spread - media) / desv

    atr_spread = _true_range_log(df_a).rolling(ventana).mean() - \
        beta * 0  # placeholder para mantener forma, sustituido abajo

    # rango medio verdadero del propio spread (construido como serie sintética)
    spread_high = np.log(df_a["high"]) - beta * np.log(df_b["high"])
    spread_low = np.log(df_a["low"]) - beta * np.log(df_b["low"])
    spread_prev = spread.shift(1)
    tr_spread = pd.concat([
        (spread_high - spread_low).abs(),
        (spread_high - spread_prev).abs(),
        (spread_low - spread_prev).abs(),
    ], axis=1).max(axis=1)
    atr_spread = tr_spread.rolling(ventana).mean()

    # percentil 40 histórico del ATR del spread, calculado solo con datos pasados
    atr_percentil_40 = atr_spread.expanding(min_periods=ventana).quantile(0.40)

    df = pd.DataFrame(index=df_a.index)
    df["beta"] = beta
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["zscore"] = zscore
    df["atr_spread"] = atr_spread
    df["atr_percentil_40"] = atr_percentil_40
    df["rango_suficiente"] = atr_spread > atr_percentil_40
    return df


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    zscore = ind["zscore"]
    rango_ok = ind["rango_suficiente"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.to_numpy()
    rango_vals = rango_ok.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]
        ok = rango_vals[i]

        if math.isnan(z):
            if posicion == 1:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0
            continue

        if posicion == 0:
            if ok and z < -umbral_entrada:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ok and z > umbral_entrada:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(z) < umbral_salida or abs(z) > umbral_stop or barras_en_posicion >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(z) < umbral_salida or abs(z) > umbral_stop or barras_en_posicion >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto