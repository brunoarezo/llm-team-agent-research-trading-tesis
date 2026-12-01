import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_len": (10, 40, "int"),
    "exit_len": (5, 25, "int"),
    "atr_len": (7, 30, "int"),
    "vol_floor": (0.7, 1.5, "float"),
    "stop_atr": (2.0, 6.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, entry_len, exit_len, atr_len, vol_floor, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada: máximo de las últimas entry_len barras, excluyendo la actual
    entry_channel_high = high.rolling(entry_len).max().shift(1)

    # Canal de salida: mínimo de las últimas exit_len barras, excluyendo la actual
    exit_channel_low = low.rolling(exit_len).min().shift(1)

    # ATR y su media móvil de 100 barras, para detectar expansión de volatilidad
    tr = _true_range(df)
    atr = tr.rolling(atr_len).mean()
    atr_avg100 = atr.rolling(100).mean()
    vol_expansion = atr / atr_avg100

    # Máximo alcanzado desde la última señal de entrada (usado para el trailing stop)
    is_breakout = (close > entry_channel_high) & (vol_expansion > vol_floor)
    entry_marker = is_breakout.astype(int)
    # id de "tramo" desde la última entrada, para calcular el máximo acumulado post-entrada
    trade_id = entry_marker.cumsum()
    running_max_since_entry = close.groupby(trade_id).cummax()

    trailing_stop_level = running_max_since_entry - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["atr"] = atr
    out["atr_avg100"] = atr_avg100
    out["vol_expansion"] = vol_expansion
    out["running_max_since_entry"] = running_max_since_entry
    out["trailing_stop_level"] = trailing_stop_level

    return out


def generate_signals(df, entry_len, exit_len, atr_len, vol_floor, stop_atr):
    ind = indicators(df, entry_len, exit_len, atr_len, vol_floor, stop_atr)
    close = df["close"]

    entries = (close > ind["entry_channel_high"]) & (ind["vol_expansion"] > vol_floor)

    exit_channel_break = close < ind["exit_channel_low"]
    exit_trailing_stop = close < ind["trailing_stop_level"]
    exits = exit_channel_break | exit_trailing_stop

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits