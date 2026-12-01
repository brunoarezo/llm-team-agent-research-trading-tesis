import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rsi_n": (8, 25, "int"),
    "rsi_entry": (20.0, 40.0, "float"),
    "rsi_exit": (50.0, 70.0, "float"),
    "ma_long": (80, 250, "int"),
    "hold_max": (10, 60, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, rsi_n, rsi_entry, rsi_exit, ma_long, hold_max):
    close = df["close"]
    rsi = _rsi(close, rsi_n)
    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["ma_long"] = ma
    out["above_ma"] = (close > ma).astype(float)
    out["rsi_entry_level"] = rsi_entry
    out["rsi_exit_level"] = rsi_exit
    return out


def generate_signals(df, rsi_n, rsi_entry, rsi_exit, ma_long, hold_max):
    close = df["close"]
    rsi = _rsi(close, rsi_n)
    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()

    valid = rsi.notna() & ma.notna()

    entries_raw = valid & (rsi < rsi_entry) & (close > ma)
    exit_rsi = valid & (rsi > rsi_exit)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries_raw.to_numpy()
    exit_rsi_arr = exit_rsi.to_numpy()
    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_rsi_arr[i] or bars_in_pos >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits