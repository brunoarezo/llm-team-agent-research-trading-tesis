import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 120, "int"),
    "rsi_n": (5, 10, "int"),
    "rsi_buy": (20.0, 35.0, "float"),
    "rsi_exit": (45.0, 65.0, "float"),
    "hold_max": (10, 40, "int"),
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
    return rsi


def indicators(df, trend_n, rsi_n, rsi_buy, rsi_exit, hold_max):
    close = df["close"]

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()
    rsi = _rsi(close, rsi_n)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["rsi"] = rsi
    out["above_trend"] = close > trend_ma
    out["dist_to_trend"] = close - trend_ma
    return out


def generate_signals(df, trend_n, rsi_n, rsi_buy, rsi_exit, hold_max):
    close = df["close"]

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()
    rsi = _rsi(close, rsi_n)

    in_trend = close > trend_ma
    oversold = rsi < rsi_buy

    entries = (in_trend & oversold).fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    trend_vals = trend_ma.to_numpy()
    rsi_vals = rsi.to_numpy()
    entries_vals = entries.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            rsi_ok = not np.isnan(rsi_vals[i]) and rsi_vals[i] > rsi_exit
            trend_ok = not np.isnan(trend_vals[i]) and close_vals[i] >= trend_vals[i]
            forced = bars_held >= hold_max
            if rsi_ok or trend_ok or forced:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            bars_held = 0

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series