import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_lookback": (10, 60, "int"),
    "exit_lookback": (3, 20, "int"),
    "margin_atr": (0.0, 0.8, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def indicators(df, entry_lookback, exit_lookback, margin_atr):
    atr = _atr(df, 14)

    # Máximo de highs de las entry_lookback barras ANTERIORES (excluye la actual)
    entry_channel_high = df["high"].shift(1).rolling(
        window=entry_lookback, min_periods=entry_lookback
    ).max()

    # Mínimo de lows de las exit_lookback barras ANTERIORES (excluye la actual)
    exit_channel_low = df["low"].shift(1).rolling(
        window=exit_lookback, min_periods=exit_lookback
    ).min()

    entry_level = entry_channel_high + margin_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["entry_level"] = entry_level
    return out


def generate_signals(df, entry_lookback, exit_lookback, margin_atr):
    ind = indicators(df, entry_lookback, exit_lookback, margin_atr)

    entries = (df["close"] > ind["entry_level"]) & ind["entry_level"].notna()
    exits = (df["close"] < ind["exit_channel_low"]) & ind["exit_channel_low"].notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits