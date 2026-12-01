import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (50, 250, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_low": (20.0, 45.0, "float"),
    "rsi_high": (55.0, 80.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~(avg_gain == 0.0), 0.0)
    return rsi


def indicators(df, ma_slow, rsi_n, rsi_low, rsi_high, hold_max):
    close = df["close"]
    sma_slow = close.rolling(ma_slow, min_periods=ma_slow).mean()
    rsi = _rsi(close, rsi_n)
    uptrend = close > sma_slow

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    return out


def generate_signals(df, ma_slow, rsi_n, rsi_low, rsi_high, hold_max):
    close = df["close"]
    sma_slow = close.rolling(ma_slow, min_periods=ma_slow).mean()
    rsi = _rsi(close, rsi_n)
    uptrend = close > sma_slow

    rsi_prev = rsi.shift(1)
    cross_up = (rsi_prev < rsi_low) & (rsi >= rsi_low)

    entries = (cross_up & uptrend).fillna(False)

    trend_break = ~uptrend
    rsi_exit = rsi > rsi_high

    n = len(df)
    entries_arr = entries.to_numpy()
    trend_break_arr = trend_break.fillna(True).to_numpy()
    rsi_exit_arr = rsi_exit.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if trend_break_arr[i] or rsi_exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits