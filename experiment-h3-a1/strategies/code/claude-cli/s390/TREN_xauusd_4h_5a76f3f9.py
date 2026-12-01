import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_larga": (30, 150, "int"),
    "ventana_mom": (10, 60, "int"),
    "ventana_vol": (10, 40, "int"),
    "trail_barras": (5, 40, "int"),
}


def indicators(df, ventana_larga, ventana_mom, ventana_vol, trail_barras):
    close = df["close"]

    sma_larga = close.rolling(ventana_larga).mean()
    mom = close - close.shift(ventana_mom)

    ret = close.pct_change()
    vol_actual = ret.rolling(ventana_vol).std()
    vol_mediana = vol_actual.rolling(4 * ventana_vol).median()

    trail_min = close.shift(1).rolling(trail_barras).min()

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["mom"] = mom
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["trail_min"] = trail_min
    return out


def generate_signals(df, ventana_larga, ventana_mom, ventana_vol, trail_barras):
    ind = indicators(df, ventana_larga, ventana_mom, ventana_vol, trail_barras)
    close = df["close"]

    cond_tendencia = close > ind["sma_larga"]
    cond_mom = close > close.shift(ventana_mom)
    cond_vol = ind["vol_actual"] < ind["vol_mediana"]

    entries = (cond_tendencia & cond_mom & cond_vol).fillna(False)

    exits = ((close < ind["trail_min"]) | (close < ind["sma_larga"])).fillna(False)

    return entries, exits