import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_period": (15, 80, "int"),   # N: barras del canal Donchian de entrada (ruptura de máximos)
    "exit_period": (5, 40, "int"),     # K: barras del canal Donchian de salida (trailing corto)
    "ma_period": (10, 100, "int"),     # M: media móvil que filtra la dirección dominante
}


def indicators(df, entry_period, exit_period, ma_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada: máximo de las N barras PREVIAS (excluye la barra actual)
    donchian_entry_high = high.shift(1).rolling(window=entry_period, min_periods=entry_period).max()

    # Canal de salida: mínimo de las K barras PREVIAS (excluye la barra actual)
    donchian_exit_low = low.shift(1).rolling(window=exit_period, min_periods=exit_period).min()

    # Media móvil simple sobre el cierre, usando solo información hasta la barra actual
    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_entry_high"] = donchian_entry_high
    out["donchian_exit_low"] = donchian_exit_low
    out["ma"] = ma
    out["close"] = close
    return out


def generate_signals(df, entry_period, exit_period, ma_period):
    ind = indicators(df, entry_period, exit_period, ma_period)

    close = df["close"]

    breakout_up = close > ind["donchian_entry_high"]
    above_ma = close > ind["ma"]

    entries = (breakout_up & above_ma).fillna(False)

    breakdown_short = close < ind["donchian_exit_low"]
    exits = breakdown_short.fillna(False)

    return entries, exits