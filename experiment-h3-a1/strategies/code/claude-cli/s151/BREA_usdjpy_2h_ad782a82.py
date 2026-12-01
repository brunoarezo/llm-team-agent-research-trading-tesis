import numpy as np
import pandas as pd

PARAM_SPACE = {
    "donchian_n": (10, 80, "int"),      # barras del canal de ruptura (Donchian alto)
    "compress_n": (5, 30, "int"),       # ventana corta para medir la compresion previa
    "atr_n": (20, 100, "int"),          # ventana larga de referencia de volatilidad (ATR)
    "compress_ratio": (0.3, 1.2, "float"),  # umbral: compresion corta < ratio * ATR largo
    "trail_n": (5, 40, "int"),          # barras del trailing de minimos para la salida
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    r1 = df["high"] - df["low"]
    r2 = (df["high"] - prev_close).abs()
    r3 = (df["low"] - prev_close).abs()
    tr = pd.concat([r1, r2, r3], axis=1).max(axis=1)
    return tr


def indicators(df, donchian_n, compress_n, atr_n, compress_ratio, trail_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True range de cada barra (usa solo datos de la propia barra y la anterior).
    tr = _true_range(df)

    # Para juzgar si el mercado "venia comprimido" antes de la ruptura, se usa
    # el TR desplazado una barra: asi la propia barra de ruptura (que suele
    # tener rango amplio) no contamina la medida de compresion previa.
    tr_prev = tr.shift(1)
    compress_avg = tr_prev.rolling(compress_n, min_periods=compress_n).mean()
    atr_long = tr_prev.rolling(atr_n, min_periods=atr_n).mean()
    compress_level = compress_avg / atr_long

    # Canal de ruptura: maximo de las donchian_n barras PREVIAS (excluye la actual).
    donchian_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    # Trailing de minimos para la salida: minimo de las trail_n barras previas.
    trail_low = low.shift(1).rolling(trail_n, min_periods=trail_n).min()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "compress_avg": compress_avg,
            "atr_long": atr_long,
            "compress_level": compress_level,
            "donchian_high": donchian_high,
            "trail_low": trail_low,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, compress_n, atr_n, compress_ratio, trail_n):
    ind = indicators(df, donchian_n, compress_n, atr_n, compress_ratio, trail_n)
    close = df["close"]

    was_compressed = ind["compress_level"] < compress_ratio
    breakout = close > ind["donchian_high"]

    entries = (breakout & was_compressed).fillna(False)

    exits = (close < ind["trail_low"]).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits