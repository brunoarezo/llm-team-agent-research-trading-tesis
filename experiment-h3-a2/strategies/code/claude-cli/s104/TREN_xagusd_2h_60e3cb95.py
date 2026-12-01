import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "trend_n": (10, 80, "int"),
    "slope_lag": (3, 30, "int"),
    "exit_n": (5, 40, "int"),
    "max_hold": (10, 120, "int"),
}


def indicators(df, break_n, trend_n, slope_lag, exit_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las últimas `break_n` barras CERRADAS (excluye la barra actual)
    channel_high = high.rolling(break_n).max().shift(1)

    # Mínimo de las últimas `exit_n` barras CERRADAS (excluye la barra actual)
    channel_low_exit = low.rolling(exit_n).min().shift(1)

    # Media móvil de tendencia sobre el cierre (incluye la barra actual, ya cerrada)
    sma_trend = close.rolling(trend_n).mean()

    # Valor de esa media `slope_lag` barras atrás -> proxy de pendiente
    sma_trend_lag = sma_trend.shift(slope_lag)

    out = pd.DataFrame(
        {
            "channel_high": channel_high,
            "channel_low_exit": channel_low_exit,
            "sma_trend": sma_trend,
            "sma_trend_lag": sma_trend_lag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, break_n, trend_n, slope_lag, exit_n, max_hold):
    ind = indicators(df, break_n, trend_n, slope_lag, exit_n, max_hold)
    close = df["close"]

    breakout = close > ind["channel_high"]
    above_trend = close > ind["sma_trend"]
    trend_rising = ind["sma_trend"] > ind["sma_trend_lag"]

    entries = (breakout & above_trend & trend_rising).fillna(False)

    channel_break = (close < ind["channel_low_exit"]).fillna(False)

    # Barras transcurridas desde la última señal de entrada (solo usa pasado)
    n = len(df)
    bar_pos = np.arange(n)
    entry_bar = np.where(entries.values, bar_pos, np.nan)
    entry_bar_ffill = pd.Series(entry_bar, index=df.index).ffill()
    bars_since_entry = bar_pos - entry_bar_ffill.values
    max_hold_exit = pd.Series(
        np.where(np.isnan(entry_bar_ffill.values), False, bars_since_entry >= max_hold),
        index=df.index,
    )

    exits = (channel_break | max_hold_exit).fillna(False)

    return entries, exits