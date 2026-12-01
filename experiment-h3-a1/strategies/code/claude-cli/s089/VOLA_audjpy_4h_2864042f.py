import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "lookback": (40, 200, "int"),
    "pct_umbral": (0.05, 0.4, "float"),
    "ma_n": (10, 80, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, vol_n, lookback, pct_umbral, ma_n, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    vol_pct_rank = realized_vol.rolling(lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )
    vol_median = realized_vol.rolling(lookback).median()

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_pct_rank"] = vol_pct_rank
    out["vol_median"] = vol_median
    out["ma"] = ma
    out["above_ma"] = close > ma
    return out


def generate_signals(df, vol_n, lookback, pct_umbral, ma_n, hold_max):
    ind = indicators(df, vol_n, lookback, pct_umbral, ma_n, hold_max)
    close = df["close"]

    compresion = ind["vol_pct_rank"] <= pct_umbral
    tendencia_ok = close > ind["ma"]

    entries = (compresion & tendencia_ok).fillna(False)

    vol_expandida = ind["realized_vol"] > ind["vol_median"]
    rompe_ma = close < ind["ma"]

    n = len(df)
    entries_arr = entries.to_numpy()
    vol_expandida_arr = vol_expandida.fillna(False).to_numpy()
    rompe_ma_arr = rompe_ma.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = vol_expandida_arr[i] or rompe_ma_arr[i] or barras_en_posicion >= hold_max
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits