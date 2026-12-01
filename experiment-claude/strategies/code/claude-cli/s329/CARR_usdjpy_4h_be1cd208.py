import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 120, "int"),
    "rsi_len": (7, 21, "int"),
    "rsi_buy": (30.0, 50.0, "float"),
    "rsi_exit": (55.0, 75.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _rsi(close, length):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, trend_len, rsi_len, rsi_buy, rsi_exit, hold_max):
    close = df["close"]

    sma = close.rolling(trend_len, min_periods=trend_len).mean()
    rsi = _rsi(close, rsi_len)
    roll_min = close.rolling(trend_len, min_periods=trend_len).min()
    margin = roll_min.abs() * 0.001
    floor_level = roll_min + margin

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["rsi"] = rsi
    out["roll_min"] = roll_min
    out["floor_level"] = floor_level
    out["above_trend"] = close > sma
    out["above_floor"] = close > floor_level
    return out


def generate_signals(df, trend_len, rsi_len, rsi_buy, rsi_exit, hold_max):
    close = df["close"]
    ind = indicators(df, trend_len, rsi_len, rsi_buy, rsi_exit, hold_max)

    sma = ind["sma"]
    rsi = ind["rsi"]
    floor_level = ind["floor_level"]

    valid = sma.notna() & floor_level.notna()

    entries_raw = (
        valid
        & (close > sma)
        & (rsi < rsi_buy)
        & (close > floor_level)
    )

    exit_signal_raw = valid & ((rsi > rsi_exit) | (close < sma))

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_np = entries_raw.to_numpy()
    exit_np = exit_signal_raw.to_numpy()
    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_np[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_np[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits