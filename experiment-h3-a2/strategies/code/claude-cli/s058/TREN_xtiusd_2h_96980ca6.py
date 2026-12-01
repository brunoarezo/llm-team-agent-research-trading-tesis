import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "n_filtro": (20, 150, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    close = df["close"]

    donchian_high_entry = close.shift(1).rolling(n_entrada).max()
    donchian_low_exit = close.shift(1).rolling(n_salida).min()
    trend_filter = close.rolling(n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_filter_ma"] = trend_filter
    out["close"] = close

    return out


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)
    close = ind["close"]

    breakout_up = close > ind["donchian_high_entry"]
    above_trend = close > ind["trend_filter_ma"]

    entries = breakout_up & above_trend
    entries = entries.fillna(False)

    breakdown = close < ind["donchian_low_exit"]
    below_trend = close < ind["trend_filter_ma"]

    exits = breakdown | below_trend
    exits = exits.fillna(False)

    return entries, exits