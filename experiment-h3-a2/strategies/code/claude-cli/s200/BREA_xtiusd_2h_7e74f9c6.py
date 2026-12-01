import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_mult": (1.2, 4.0, "float"),
    "range_n": (5, 30, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, rango_mult, range_n, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de la barra actual (ya cerrada)
    bar_range = high - low

    # Media del rango de las range_n barras ANTERIORES (excluye la barra actual)
    avg_range = bar_range.shift(1).rolling(range_n).mean()

    # Ratio de expansión de rango vs su propia media histórica
    range_ratio = bar_range / avg_range.replace(0.0, np.nan)

    # Posición del cierre dentro del rango propio de la barra (0 = low, 1 = high)
    span = bar_range.replace(0.0, np.nan)
    close_pos = (close - low) / span

    # Media simple de cierres (incluye la barra actual, ya cerrada)
    sma_close = close.rolling(ma_n).mean()
    dist_to_ma = close - sma_close

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["sma_close"] = sma_close
    out["dist_to_ma"] = dist_to_ma
    return out


def generate_signals(df, rango_mult, range_n, ma_n, hold_bars):
    ind = indicators(df, rango_mult, range_n, ma_n, hold_bars)

    range_expansion = ind["range_ratio"] > rango_mult
    upper_third = ind["close_pos"] >= (2.0 / 3.0)
    above_ma = df["close"] > ind["sma_close"]

    entries = (range_expansion & upper_third & above_ma).fillna(False)
    entries = entries.astype(bool)

    # Salida por tiempo: hold_bars barras después de cada entrada
    time_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida por tendencia: cierre por debajo de la media simple
    trend_exit = (df["close"] < ind["sma_close"]).fillna(False).astype(bool)

    exits = (time_exit | trend_exit).astype(bool)

    return entries, exits