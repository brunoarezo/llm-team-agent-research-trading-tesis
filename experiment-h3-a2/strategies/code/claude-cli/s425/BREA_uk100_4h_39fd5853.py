import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 70, "int"),
    "atr_margin_mult": (0.0, 1.5, "float"),
    "exit_n": (5, 30, "int"),
    "atr_period": (5, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, donchian_n, atr_margin_mult, exit_n, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Canal de entrada: máximo de las donchian_n barras anteriores, sin incluir la actual
    entry_channel_high = high.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    # Canal de salida: mínimo de las exit_n barras anteriores, sin incluir la actual
    exit_channel_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    breakout_level = entry_channel_high + atr_margin_mult * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["breakout_level"] = breakout_level
    out["close"] = close
    return out


def generate_signals(df, donchian_n, atr_margin_mult, exit_n, atr_period):
    ind = indicators(df, donchian_n, atr_margin_mult, exit_n, atr_period)

    close = df["close"]

    raw_entries = close > ind["breakout_level"]
    raw_exits = close < ind["exit_channel_low"]

    valid = ind["breakout_level"].notna() & ind["exit_channel_low"].notna()
    raw_entries = raw_entries & valid
    raw_exits = raw_exits & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entries_vals = raw_entries.to_numpy()
    exits_vals = raw_exits.to_numpy()
    entries_out = entries.to_numpy().copy()
    exits_out = exits.to_numpy().copy()

    for i in range(len(df)):
        if not in_position:
            if entries_vals[i]:
                entries_out[i] = True
                in_position = True
        else:
            if exits_vals[i]:
                exits_out[i] = True
                in_position = False

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits