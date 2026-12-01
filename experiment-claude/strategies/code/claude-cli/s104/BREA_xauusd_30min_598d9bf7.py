import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "range_mult": (1.05, 2.5, "float"),
    "atr_n": (10, 40, "int"),
    "trend_ma": (20, 120, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, break_n, range_mult, atr_n, trend_ma, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = tr.rolling(atr_n).mean()

    # máximo de las últimas break_n barras SIN incluir la actual
    rolling_high = high.shift(1).rolling(break_n).max()

    # mínimo de las últimas exit_n barras SIN incluir la actual (para trailing stop)
    rolling_low_exit = low.shift(1).rolling(exit_n).min()

    ma_trend = close.rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_avg"] = atr_avg
    out["range_ratio"] = tr / atr_avg
    out["rolling_high_break"] = rolling_high
    out["rolling_low_exit"] = rolling_low_exit
    out["ma_trend"] = ma_trend
    out["close"] = close
    return out


def generate_signals(df, break_n, range_mult, atr_n, trend_ma, exit_n):
    ind = indicators(df, break_n, range_mult, atr_n, trend_ma, exit_n)

    close = df["close"]

    breakout = close > ind["rolling_high_break"]
    expansion = ind["range_ratio"] > range_mult
    uptrend = close > ind["ma_trend"]

    entries = breakout & expansion & uptrend
    entries = entries.fillna(False)

    # Salida: trailing stop por debajo del mínimo de las últimas exit_n barras
    # (el límite de hold_max barras lo aplica la capa de portfolio al gestionar
    # la posición; aquí expresamos la condición de salida basada en precio)
    trailing_stop = close < ind["rolling_low_exit"]
    exits = trailing_stop.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits