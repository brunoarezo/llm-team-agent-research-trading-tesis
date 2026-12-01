import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_don": (10, 60, "int"),        # canal de entrada (ruptura de máximos)
    "n_salida": (5, 30, "int"),      # canal de salida (más corto que n_don)
    "n_part": (3, 20, "int"),        # ventana corta de participación (volumen de tics)
    "k_part": (1.0, 2.5, "float"),   # múltiplo exigido de participación creciente
}


def indicators(df, n_don, n_salida, n_part, k_part):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de las n_don barras ANTERIORES (excluida la actual): shift(1) antes de comparar.
    donchian_high = high.rolling(window=n_don, min_periods=n_don).max().shift(1)

    # Mínimo de las n_salida barras ANTERIORES (excluida la actual).
    donchian_low_exit = low.rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    # Media móvil simple de n_don barras de cierre (incluye la barra actual, ya cerrada).
    sma_don = close.rolling(window=n_don, min_periods=n_don).mean()

    # Volumen de tics medio reciente (últimas n_part barras, incluida la actual ya cerrada).
    vol_ma_short = volume.rolling(window=n_part, min_periods=n_part).mean()

    # Volumen de tics medio del tramo previo, de n_part*4 barras, que termina justo
    # antes de que empiece la ventana corta (sin solaparse y sin usar datos futuros).
    n_long = n_part * 4
    vol_ma_long = volume.rolling(window=n_long, min_periods=n_long).mean().shift(n_part)

    participation_ratio = vol_ma_short / vol_ma_long

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_don"] = sma_don
    out["vol_ma_short"] = vol_ma_short
    out["vol_ma_long"] = vol_ma_long
    out["participation_ratio"] = participation_ratio
    return out


def generate_signals(df, n_don, n_salida, n_part, k_part):
    ind = indicators(df, n_don, n_salida, n_part, k_part)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    participation_ok = ind["participation_ratio"] > k_part

    entries = (breakout & participation_ok).fillna(False)

    # Salida 1: cierre por debajo del canal de salida (más corto).
    exit_channel = close < ind["donchian_low_exit"]

    # Salida 2: cruce del cierre por debajo de la SMA de n_don (evento de cruce,
    # no solo estado, usando únicamente valores ya conocidos hasta la barra actual).
    sma = ind["sma_don"]
    close_prev = close.shift(1)
    sma_prev = sma.shift(1)
    cross_below_sma = (close < sma) & (close_prev >= sma_prev)

    exits = (exit_channel | cross_below_sma).fillna(False)

    return entries, exits