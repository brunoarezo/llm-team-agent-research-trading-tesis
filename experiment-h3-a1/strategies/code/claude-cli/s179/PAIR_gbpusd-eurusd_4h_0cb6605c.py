import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(lookback, min_periods=lookback).mean()
    desv = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - media) / desv

    atr_period = 20
    range_median_window = 100

    atr_a = _atr(df_a, atr_period)
    rel_range_a = atr_a / df_a["close"]
    rel_range_a_med = rel_range_a.rolling(
        range_median_window, min_periods=range_median_window
    ).median()

    atr_b = _atr(df_b, atr_period)
    rel_range_b = atr_b / df_b["close"]
    rel_range_b_med = rel_range_b.rolling(
        range_median_window, min_periods=range_median_window
    ).median()

    compresion = (rel_range_a < rel_range_a_med) & (rel_range_b < rel_range_b_med)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["rel_range_a"] = rel_range_a
    out["rel_range_a_med"] = rel_range_a_med
    out["rel_range_b"] = rel_range_b
    out["rel_range_b_med"] = rel_range_b_med
    out["compresion"] = compresion

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]
    compresion = ind["compresion"].fillna(False)

    valid = z.notna()

    entradas_largo = valid & compresion & (z < -z_entry)
    entradas_corto = valid & compresion & (z > z_entry)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    entradas_largo_final = pd.Series(False, index=df_a.index)
    entradas_corto_final = pd.Series(False, index=df_a.index)

    z_vals = z.values
    ent_largo_vals = entradas_largo.values
    ent_corto_vals = entradas_corto.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_largo_out = np.zeros(n, dtype=bool)
    ent_corto_out = np.zeros(n, dtype=bool)
    sal_largo_out = np.zeros(n, dtype=bool)
    sal_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi) if zi is not None else False
        try:
            zi_valid = not np.isnan(zi)
        except TypeError:
            zi_valid = False

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if zi_valid and abs(zi) < z_exit:
                salir = True
            elif zi_valid and abs(zi) > z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sal_largo_out[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if zi_valid and abs(zi) < z_exit:
                salir = True
            elif zi_valid and abs(zi) > z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sal_corto_out[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if ent_largo_vals[i]:
                ent_largo_out[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ent_corto_vals[i]:
                ent_corto_out[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = pd.Series(ent_largo_out, index=df_a.index)
    entradas_corto_final = pd.Series(ent_corto_out, index=df_a.index)
    salidas_largo = pd.Series(sal_largo_out, index=df_a.index)
    salidas_corto = pd.Series(sal_corto_out, index=df_a.index)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto