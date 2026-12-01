import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "hold_base": (3, 30, "int"),
    "mult_rango": (1.2, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, lookback, z_entrada, hold_base, mult_rango):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(lookback, min_periods=lookback).mean()
    desvio = spread.rolling(lookback, min_periods=lookback).std()
    zscore = (spread - media) / desvio

    spread_high = np.log(df_a["high"]) - np.log(df_b["low"])
    spread_low = np.log(df_a["low"]) - np.log(df_b["high"])
    spread_close_prev = spread.shift(1)
    tr1 = spread_high - spread_low
    tr2 = (spread_high - spread_close_prev).abs()
    tr3 = (spread_low - spread_close_prev).abs()
    rango_verdadero = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    rango_medio_5 = rango_verdadero.rolling(5, min_periods=5).mean()
    rango_mediana = rango_medio_5.rolling(lookback, min_periods=lookback).median()

    rango_alto = rango_medio_5 > rango_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["rango_verdadero"] = rango_verdadero
    out["rango_medio_5"] = rango_medio_5
    out["rango_mediana"] = rango_mediana
    out["rango_alto"] = rango_alto
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, hold_base, mult_rango):
    ind = indicators(df_a, df_b, lookback, z_entrada, hold_base, mult_rango)
    zscore = ind["zscore"]
    rango_alto = ind["rango_alto"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = zscore.notna() & rango_alto.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    horizonte_actual = 0

    z_vals = zscore.values
    rango_alto_vals = rango_alto.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        z = z_vals[i]

        if posicion == 0:
            if z < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
                horizonte_actual = hold_base * (mult_rango if rango_alto_vals[i] else 1.0)
            elif z > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
                horizonte_actual = hold_base * (mult_rango if rango_alto_vals[i] else 1.0)
        elif posicion == 1:
            barras_en_pos += 1
            if z >= 0 or barras_en_pos >= horizonte_actual:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if z <= 0 or barras_en_pos >= horizonte_actual:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto