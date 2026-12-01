import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "range_mult": (1.2, 4.0, "float"),
    "atr_period": (10, 40, "int"),
    "hold_max": (3, 48, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, range_mult, atr_period, hold_max):
    # df_a = xagusd (plata), df_b = xauusd (oro)
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    residuo = log_a - log_b

    media = residuo.rolling(lookback).mean()
    desv = residuo.rolling(lookback).std()
    z = (residuo - media) / desv

    prev_close_a = close_a.shift(1)
    true_range = pd.concat(
        [
            df_a["high"] - df_a["low"],
            (df_a["high"] - prev_close_a).abs(),
            (df_a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras estrictamente anteriores a la actual,
    # para que la propia barra de rango anómalo no contamine su umbral.
    atr = true_range.rolling(atr_period).mean().shift(1)

    range_ratio = true_range / atr

    out = pd.DataFrame(
        {
            "residuo": residuo,
            "z": z,
            "true_range": true_range,
            "atr": atr,
            "range_ratio": range_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, range_mult, atr_period, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, range_mult, atr_period, hold_max)
    z = ind["z"]
    range_ratio = ind["range_ratio"]

    filtro_expansion = (range_ratio > range_mult).fillna(False)
    cand_largo = ((z < -z_entry) & filtro_expansion).fillna(False)
    cand_corto = ((z > z_entry) & filtro_expansion).fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.values

    for i in range(n):
        z_i = z_vals[i]
        z_valid = not math.isnan(z_i) if z_i is not None else False

        if position == 0:
            if bool(cand_largo.iloc[i]) and not bool(cand_corto.iloc[i]):
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif bool(cand_corto.iloc[i]):
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            cierre_por_reversion = z_valid and abs(z_i) < 0.3
            cierre_por_tiempo = bars_in_trade >= hold_max

            if cierre_por_reversion or cierre_por_tiempo:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto