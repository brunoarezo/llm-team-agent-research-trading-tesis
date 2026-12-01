import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rv_corto": (8, 32, "int"),
    "rv_ventana": (600, 2400, "int"),
    "umbral_bajo": (0.2, 0.4, "float"),
    "umbral_alto": (0.6, 0.8, "float"),
    "tendencia_n": (60, 220, "int"),
}


def indicators(df, rv_corto, rv_ventana, umbral_bajo, umbral_alto, tendencia_n):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    sq_ret = log_ret ** 2

    rv = sq_ret.rolling(window=rv_corto, min_periods=rv_corto).sum()

    rv_q = rv.rolling(window=rv_ventana, min_periods=rv_ventana).rank(pct=True)

    ventana_corta = max(int(rv_ventana / 4), 2)
    rv_media_corta = rv.rolling(window=ventana_corta, min_periods=ventana_corta).mean()

    sma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    comprimiendo = rv_media_corta < rv_media_corta.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_q"] = rv_q
    out["rv_media_corta"] = rv_media_corta
    out["sma_tendencia"] = sma_tendencia
    out["comprimiendo"] = comprimiendo
    return out


def generate_signals(df, rv_corto, rv_ventana, umbral_bajo, umbral_alto, tendencia_n):
    ind = indicators(df, rv_corto, rv_ventana, umbral_bajo, umbral_alto, tendencia_n)
    close = df["close"]

    rv_q = ind["rv_q"]
    comprimiendo = ind["comprimiendo"]
    sma = ind["sma_tendencia"]

    barata = rv_q < umbral_bajo
    cara = rv_q > umbral_alto
    sobre_tendencia = close > sma
    bajo_tendencia = close < sma

    entries_cond = barata & comprimiendo & sobre_tendencia
    exits_cond = cara | bajo_tendencia

    valid = rv_q.notna() & sma.notna() & comprimiendo.notna()
    entries_cond = entries_cond & valid
    exits_cond = exits_cond & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    entries_arr = entries_cond.to_numpy()
    exits_arr = exits_cond.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entries_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
        else:
            if exits_arr[i]:
                exits.iloc[i] = True
                en_posicion = False

    return entries, exits