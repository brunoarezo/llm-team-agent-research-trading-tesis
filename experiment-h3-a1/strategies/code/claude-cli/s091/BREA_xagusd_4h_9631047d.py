import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 120, "int"),
    "trend_n": (50, 400, "int"),
    "exit_n": (5, 60, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian de entrada: máximo de las últimas donchian_n barras,
    # excluyendo la barra actual (shift(1) antes del rolling).
    donchian_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    # Canal de salida: mínimo de las últimas exit_n barras, excluyendo la actual.
    donchian_low_exit = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    # Media móvil de tendencia y su valor desplazado trend_n/4 barras atrás
    # para medir la pendiente.
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    slope_lag = max(1, trend_n // 4)
    sma_trend_lag = sma_trend.shift(slope_lag)
    slope = sma_trend - sma_trend_lag

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_trend"] = sma_trend
    out["sma_trend_lag"] = sma_trend_lag
    out["slope"] = slope
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, hold_max):
    ind = indicators(df, donchian_n, trend_n, exit_n, hold_max)
    close = df["close"]

    raw_entry = (
        (close > ind["donchian_high"])
        & (close > ind["sma_trend"])
        & (ind["slope"] > 0)
    )
    raw_entry = raw_entry.fillna(False).to_numpy(copy=True)

    raw_exit_price = (close < ind["donchian_low_exit"]).fillna(False).to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if raw_exit_price[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index, name="entries")
    exits = pd.Series(exits, index=df.index, name="exits")
    return entries, exits