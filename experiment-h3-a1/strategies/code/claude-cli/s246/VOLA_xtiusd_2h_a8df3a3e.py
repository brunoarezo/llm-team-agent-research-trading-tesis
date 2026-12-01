import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "pct_compresion": (10.0, 40.0, "float"),
    "donchian_n": (10, 60, "int"),
    "mult_tics": (1.1, 3.0, "float"),
    "salida_n": (5, 30, "int"),
}

HOLD_BARS = 20  # duración máxima fija de la operación (no es parámetro libre)


def indicators(df, atr_n, pct_compresion, donchian_n, mult_tics, salida_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()

    # percentil rodante del ATR actual dentro de las últimas 200 barras (sin mirar futuro)
    window_pct = 200
    atr_percentile = atr.rolling(window_pct, min_periods=atr_n).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    donchian_high_prev = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    tick_ma50 = volume.rolling(50, min_periods=50).mean()
    tick_ratio = volume / tick_ma50

    exit_ma = close.rolling(salida_n, min_periods=salida_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["donchian_high_prev"] = donchian_high_prev
    out["tick_ma50"] = tick_ma50
    out["tick_ratio"] = tick_ratio
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, atr_n, pct_compresion, donchian_n, mult_tics, salida_n):
    ind = indicators(df, atr_n, pct_compresion, donchian_n, mult_tics, salida_n)
    close = df["close"]

    compresion = ind["atr_percentile"] < pct_compresion
    ruptura = close > ind["donchian_high_prev"]
    confirmacion_tics = ind["tick_ratio"] > mult_tics

    entries = (compresion & ruptura & confirmacion_tics).fillna(False)

    salida_media = (close < ind["exit_ma"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    salida_arr = salida_media.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if salida_arr[i] or barras_en_pos >= HOLD_BARS:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                continue
        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits