import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "vol_lookback": (50, 150, "int"),
    "hold_max": (4, 48, "int"),
}


def _spread_atr(df_a, df_b, ventana):
    s = df_a["close"] - df_b["close"]

    high_s = df_a["high"] - df_b["low"]
    low_s = df_a["low"] - df_b["high"]
    prev_s = s.shift(1)

    tr1 = (high_s - low_s).abs()
    tr2 = (high_s - prev_s).abs()
    tr3 = (low_s - prev_s).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=ventana, min_periods=ventana).mean()
    ma = s.rolling(window=ventana, min_periods=ventana).mean()

    return s, ma, atr


def indicators(df_a, df_b, ventana, k_entrada, vol_lookback, hold_max):
    s, ma, atr = _spread_atr(df_a, df_b, ventana)

    upper = ma + k_entrada * atr
    lower = ma - k_entrada * atr

    vol_med_a = df_a["volume"].rolling(window=vol_lookback, min_periods=vol_lookback).median()
    vol_med_b = df_b["volume"].rolling(window=vol_lookback, min_periods=vol_lookback).median()
    liquidez_ok = (df_a["volume"] > vol_med_a) & (df_b["volume"] > vol_med_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["ma"] = ma
    out["atr_spread"] = atr
    out["upper"] = upper
    out["lower"] = lower
    out["vol_med_a"] = vol_med_a
    out["vol_med_b"] = vol_med_b
    out["liquidez_ok"] = liquidez_ok

    return out


def generate_signals(df_a, df_b, ventana, k_entrada, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, ventana, k_entrada, vol_lookback, hold_max)

    s = ind["spread"]
    ma = ind["ma"]
    upper = ind["upper"]
    lower = ind["lower"]
    liquidez_ok = ind["liquidez_ok"].fillna(False)

    valid = s.notna() & ma.notna() & upper.notna() & lower.notna()

    barato = valid & liquidez_ok & (s < lower)
    caro = valid & liquidez_ok & (s > upper)

    cruza_ma = valid & (
        ((s >= ma) & (s.shift(1) < ma.shift(1)))
        | ((s <= ma) & (s.shift(1) > ma.shift(1)))
    )
    cruza_ma = cruza_ma.fillna(False)

    n = len(s)
    entradas_largo = pd.Series(False, index=s.index)
    salidas_largo = pd.Series(False, index=s.index)
    entradas_corto = pd.Series(False, index=s.index)
    salidas_corto = pd.Series(False, index=s.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = s.index
    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if cruza_ma.iloc[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruza_ma.iloc[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if barato.iloc[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro.iloc[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto