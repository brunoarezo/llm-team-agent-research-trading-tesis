import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_lento": (50, 200, "int"),     # ventana de la media lenta de cierre (régimen de carry) y de la media de ATR
    "atr_n": (7, 25, "int"),         # ventana del ATR (volatilidad realizada de corto plazo)
    "k_vol": (1.0, 2.0, "float"),    # entrada: ATR debe estar por debajo de k_vol * ATR medio
    "k_salida": (1.3, 2.8, "float"), # salida: ATR por encima de k_salida * ATR medio dispara el apagado
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def indicators(df, n_lento, atr_n, k_vol, k_salida):
    close = df["close"]

    # Media lenta de cierre: define el régimen de carry favorable/desfavorable.
    sma_close = close.rolling(window=n_lento, min_periods=n_lento).mean()

    # ATR causal (sin lookahead): rango verdadero suavizado con media móvil simple.
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Media de referencia del ATR reciente, usada para detectar expansión de volatilidad.
    atr_avg = atr.rolling(window=n_lento, min_periods=n_lento).mean()

    # Ratio de volatilidad: >1 implica ATR por encima de su media reciente.
    atr_ratio = atr / atr_avg

    out = pd.DataFrame(
        {
            "close": close,
            "sma_close": sma_close,
            "atr": atr,
            "atr_avg": atr_avg,
            "atr_ratio": atr_ratio,
            "umbral_entrada": k_vol * atr_avg,
            "umbral_salida": k_salida * atr_avg,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_lento, atr_n, k_vol, k_salida):
    ind = indicators(df, n_lento, atr_n, k_vol, k_salida)

    close = ind["close"]
    sma_close = ind["sma_close"]
    atr = ind["atr"]
    atr_avg = ind["atr_avg"]

    regimen_carry_favorable = close > sma_close
    volatilidad_contenida = atr < (k_vol * atr_avg)

    entries = (regimen_carry_favorable & volatilidad_contenida).fillna(False)

    volatilidad_disparada = atr > (k_salida * atr_avg)
    regimen_carry_roto = close < sma_close

    exits = (volatilidad_disparada | regimen_carry_roto).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits