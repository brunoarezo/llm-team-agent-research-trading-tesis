import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (20, 80, "int"),
    "n_slow": (30, 150, "int"),
    "n_slope": (5, 40, "int"),
    "n_trail": (10, 40, "int"),
}


def indicators(df, n_donchian, n_slow, n_slope, n_trail):
    close = df["close"]

    # Canal de Donchian de entrada: máximo de cierres de las n_donchian
    # barras CERRADAS previas (se excluye la barra actual con shift(1)).
    donchian_high = close.shift(1).rolling(window=n_donchian, min_periods=n_donchian).max()

    # Trailing de Donchian de salida: mínimo de cierres de las n_trail
    # barras cerradas previas.
    donchian_low_trail = close.shift(1).rolling(window=n_trail, min_periods=n_trail).min()

    # Media móvil lenta que define la tendencia de fondo.
    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()

    # Pendiente de la media: diferencia frente a su valor n_slope barras atrás.
    sma_slope = sma_slow - sma_slow.shift(n_slope)

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_trail": donchian_low_trail,
            "sma_slow": sma_slow,
            "sma_slope": sma_slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_donchian, n_slow, n_slope, n_trail):
    ind = indicators(df, n_donchian, n_slow, n_slope, n_trail)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    slope_positive = ind["sma_slope"] > 0

    entries = (breakout_up & slope_positive).fillna(False)

    breakdown = close < ind["donchian_low_trail"]
    slope_lost = ind["sma_slope"] <= 0

    exits = (breakdown | slope_lost).fillna(False)

    return entries, exits