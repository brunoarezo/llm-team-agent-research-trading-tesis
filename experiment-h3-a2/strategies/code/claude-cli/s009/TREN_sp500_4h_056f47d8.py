import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast": (5, 20, "int"),
    "slow": (20, 60, "int"),
    "stop_lb": (5, 40, "int"),
}


def indicators(df, fast, slow, stop_lb):
    close = df["close"]
    low = df["low"]

    sma_fast = close.rolling(fast).mean()
    sma_slow = close.rolling(slow).mean()
    # Mínimo de las últimas `stop_lb` barras, sin incluir la barra actual
    # (shift(1) evita usar el low de la propia barra en curso).
    stop_level = low.rolling(stop_lb).min().shift(1)

    return pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "stop_level": stop_level,
        },
        index=df.index,
    )


def generate_signals(df, fast, slow, stop_lb):
    close = df["close"]
    ind = indicators(df, fast, slow, stop_lb)
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    stop_level = ind["stop_level"]

    # Condición evaluada con la barra ya cerrada; la entrada se ejecuta
    # en la barra siguiente (shift(1) sobre la condición, sin usar futuro).
    trend_ok = (close > sma_slow) & (sma_fast > sma_slow)
    entries = trend_ok.shift(1).fillna(False)

    # Salida por cruce a la baja de fast sobre slow (evento del propio cierre de barra).
    fast_below_slow = sma_fast < sma_slow
    cross_down = fast_below_slow & (~fast_below_slow.shift(1).fillna(False))

    close_below_fast = close < sma_fast
    stop_hit = close < stop_level

    exits = (close_below_fast | cross_down | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits