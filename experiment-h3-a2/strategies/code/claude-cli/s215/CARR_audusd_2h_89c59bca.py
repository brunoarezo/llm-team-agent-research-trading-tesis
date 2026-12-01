import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (60, 220, "int"),
    "corto_n": (10, 40, "int"),
    "pullback_n": (3, 12, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, tendencia_n, corto_n, pullback_n, hold_max):
    close = df["close"]
    low = df["low"]

    sma_tendencia = close.rolling(tendencia_n, min_periods=tendencia_n).mean()
    sma_corto = close.rolling(corto_n, min_periods=corto_n).mean()
    min_pullback = low.rolling(pullback_n, min_periods=pullback_n).min()

    estructura_intacta = close > sma_tendencia
    debilidad_corto = close < sma_corto
    suelo_local = low <= min_pullback

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_corto"] = sma_corto
    out["min_pullback"] = min_pullback
    out["estructura_intacta"] = estructura_intacta.astype(float)
    out["debilidad_corto"] = debilidad_corto.astype(float)
    out["suelo_local"] = suelo_local.astype(float)

    return out


def generate_signals(df, tendencia_n, corto_n, pullback_n, hold_max):
    close = df["close"]
    low = df["low"]

    sma_tendencia = close.rolling(tendencia_n, min_periods=tendencia_n).mean()
    sma_corto = close.rolling(corto_n, min_periods=corto_n).mean()
    min_pullback = low.rolling(pullback_n, min_periods=pullback_n).min()

    estructura_intacta = close > sma_tendencia
    debilidad_corto = close < sma_corto
    suelo_local = low <= min_pullback

    entries_raw = (estructura_intacta & debilidad_corto & suelo_local).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_corto_vals = sma_corto.values
    sma_tendencia_vals = sma_tendencia.values
    entries_raw_vals = entries_raw.values

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            c = close_vals[i]
            sc = sma_corto_vals[i]
            st = sma_tendencia_vals[i]

            salida = False
            if not np.isnan(sc) and c > sc:
                salida = True
            if not np.isnan(st) and c < st:
                salida = True
            if bars_in_pos >= hold_max:
                salida = True

            if salida:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_raw_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s