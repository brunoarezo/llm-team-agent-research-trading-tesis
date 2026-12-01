import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (10, 40, "int"),
    "slow_n": (40, 120, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_buy": (35.0, 50.0, "float"),
    "hold_max": (10, 60, "int"),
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
    rsi = rsi.where(avg_gain != 0.0, 0.0)
    return rsi


def indicators(df, fast_n, slow_n, rsi_n, rsi_buy, hold_max):
    close = df["close"]

    fast_ma = close.rolling(fast_n, min_periods=fast_n).mean()
    slow_ma = close.rolling(slow_n, min_periods=slow_n).mean()

    slope_lookback = max(int(slow_n / 4), 1)
    slow_ma_slope = slow_ma - slow_ma.shift(slope_lookback)

    rsi = _rsi(close, rsi_n)

    trend_up = (fast_ma > slow_ma) & (slow_ma_slope > 0.0)

    above_50 = rsi > 50.0
    was_above_50_recently = above_50.rolling(10, min_periods=1).max().astype(bool)

    rsi_exit = 100.0 - rsi_buy

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_slope"] = slow_ma_slope
    out["rsi"] = rsi
    out["trend_up"] = trend_up
    out["was_above_50_recently"] = was_above_50_recently
    out["rsi_exit_level"] = rsi_exit
    return out


def generate_signals(df, fast_n, slow_n, rsi_n, rsi_buy, hold_max):
    ind = indicators(df, fast_n, slow_n, rsi_n, rsi_buy, hold_max)

    close = df["close"]
    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    rsi = ind["rsi"]
    trend_up = ind["trend_up"]
    was_above_50_recently = ind["was_above_50_recently"]
    rsi_exit_level = ind["rsi_exit_level"]

    pullback_rsi = (rsi < rsi_buy) & was_above_50_recently.shift(1).fillna(False)
    pullback_price = close < fast_ma
    pullback = pullback_rsi | pullback_price

    entries = trend_up & pullback
    entries = entries.fillna(False)

    rsi_exit_hit = rsi > rsi_exit_level
    trend_break = fast_ma < slow_ma

    exits_signal = (rsi_exit_hit | trend_break).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exits_signal_arr[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits