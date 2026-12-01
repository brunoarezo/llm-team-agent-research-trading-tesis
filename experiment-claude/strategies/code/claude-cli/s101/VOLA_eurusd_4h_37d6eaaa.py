import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (3, 10, "int"),
    "n_larga": (15, 60, "int"),
    "umbral_compresion": (0.35, 0.85, "float"),
    "n_tendencia": (20, 100, "int"),
    "max_hold": (5, 40, "int"),
}


def _atr(high, low, close, periodo):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()
    return atr


def indicators(df, n_corta, n_larga, umbral_compresion, n_tendencia, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr_corta = _atr(high, low, close, n_corta)
    atr_larga = _atr(high, low, close, n_larga)
    ratio_rango = atr_corta / atr_larga.replace(0, np.nan)

    media_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_corta"] = atr_corta
    out["atr_larga"] = atr_larga
    out["ratio_rango"] = ratio_rango
    out["media_tendencia"] = media_tendencia
    out["umbral_compresion"] = umbral_compresion
    return out


def generate_signals(df, n_corta, n_larga, umbral_compresion, n_tendencia, max_hold):
    ind = indicators(df, n_corta, n_larga, umbral_compresion, n_tendencia, max_hold)
    close = df["close"]

    ratio_rango = ind["ratio_rango"]
    media_tendencia = ind["media_tendencia"]

    condicion_compresion = ratio_rango < umbral_compresion
    condicion_tendencia = close > media_tendencia

    entradas = (condicion_compresion & condicion_tendencia).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas.to_numpy()
    ratio_arr = ratio_rango.to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            ratio_actual = ratio_arr[i]
            expansion_restaurada = (not np.isnan(ratio_actual)) and (ratio_actual > 1.0)
            hold_agotado = barras_en_posicion >= max_hold
            if expansion_restaurada or hold_agotado:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas