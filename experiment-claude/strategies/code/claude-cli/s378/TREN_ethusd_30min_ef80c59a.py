import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_window": (20, 100, "int"),
    "trend_window": (80, 300, "int"),
    "exit_window": (5, 40, "int"),
    "vol_mult": (0.8, 2.5, "float"),
}


def indicators(df, channel_window, trend_window, exit_window, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de entrada: máximo de los highs de las channel_window barras
    # anteriores, excluyendo la barra actual.
    entry_channel_high = high.shift(1).rolling(channel_window).max()

    # Canal de salida: mínimo de los lows de las exit_window barras
    # anteriores, excluyendo la barra actual.
    exit_channel_low = low.shift(1).rolling(exit_window).min()

    # Media móvil de largo plazo (filtro de régimen / pendiente).
    trend_ma = close.rolling(trend_window).mean()

    # Media de volumen de 50 barras para confirmar actividad real.
    vol_ma50 = volume.rolling(50).mean()
    vol_ratio = volume / vol_ma50

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["trend_ma"] = trend_ma
    out["vol_ma50"] = vol_ma50
    out["vol_ratio"] = vol_ratio
    out["above_trend"] = close > trend_ma
    return out


def generate_signals(df, channel_window, trend_window, exit_window, vol_mult):
    close = df["close"]

    ind = indicators(df, channel_window, trend_window, exit_window, vol_mult)

    breakout = close > ind["entry_channel_high"]
    trend_filter = close > ind["trend_ma"]
    volume_filter = ind["vol_ratio"] > vol_mult

    entries = breakout & trend_filter & volume_filter
    entries = entries.fillna(False)

    exit_channel_break = close < ind["exit_channel_low"]
    exit_trend_break = close < ind["trend_ma"]

    exits = exit_channel_break | exit_trend_break
    exits = exits.fillna(False)

    return entries, exits