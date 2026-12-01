import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (30, 150, "int"),
    "vol_n": (10, 40, "int"),
    "pct_vol": (60, 90, "int"),
    "vol_lookback": (100, 400, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_largo, vol_n, pct_vol, vol_lookback, hold_max):
    close = df["close"]

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()

    ret = close.pct_change()
    real_vol = ret.rolling(vol_n, min_periods=vol_n).std()

    q_low = pct_vol / 100.0
    q_high = (100 - pct_vol) / 100.0

    vol_pct_low = real_vol.rolling(vol_lookback, min_periods=vol_lookback).quantile(q_low)
    vol_pct_high = real_vol.rolling(vol_lookback, min_periods=vol_lookback).quantile(q_high)

    calma = real_vol < vol_pct_low
    estres = real_vol > vol_pct_high
    tendencia_alcista = close > sma_largo

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["real_vol"] = real_vol
    out["vol_pct_low"] = vol_pct_low
    out["vol_pct_high"] = vol_pct_high
    out["tendencia_alcista"] = tendencia_alcista
    out["calma"] = calma
    out["estres"] = estres

    return out


def generate_signals(df, ma_largo, vol_n, pct_vol, vol_lookback, hold_max):
    ind = indicators(df, ma_largo, vol_n, pct_vol, vol_lookback, hold_max)

    entries = (ind["tendencia_alcista"] & ind["calma"]).fillna(False)

    salida_estructura = (~ind["tendencia_alcista"]).fillna(False)
    salida_estres = ind["estres"].fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_estructura_arr = salida_estructura.to_numpy()
    salida_estres_arr = salida_estres.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_estructura_arr[i] or salida_estres_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits