import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 120, "int"),
    "lookback": (5, 30, "int"),
    "drop_pct": (0.01, 0.06, "float"),
}


def indicators(df, trend_n, lookback, drop_pct):
    close = df["close"]

    ma_larga = close.rolling(trend_n).mean()
    ma_corta = close.rolling(lookback).mean()

    half = max(trend_n // 2, 1)
    ma_larga_prev = ma_larga.shift(half)
    ma_larga_slope = ma_larga - ma_larga_prev

    dist_pct = (close - ma_corta) / ma_corta

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["ma_larga_slope"] = ma_larga_slope
    out["dist_pct"] = dist_pct
    out["umbral_caida"] = -drop_pct
    return out


def generate_signals(df, trend_n, lookback, drop_pct):
    close = df["close"]

    ma_larga = close.rolling(trend_n).mean()
    ma_corta = close.rolling(lookback).mean()

    half = max(trend_n // 2, 1)
    ma_larga_prev = ma_larga.shift(half)
    tendencia_alcista = ma_larga > ma_larga_prev

    retroceso = close < ma_corta * (1 - drop_pct)

    entries = (tendencia_alcista & retroceso).fillna(False)

    hold_max = lookback * 3

    exit_reversion = (close >= ma_corta).fillna(False)

    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    exit_reversion_arr = exit_reversion.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if exit_reversion_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_arr[i] and not exits_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits