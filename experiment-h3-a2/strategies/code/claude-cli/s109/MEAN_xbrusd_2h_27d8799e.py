import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (30, 150, "int"),
    "rsi_n": (5, 25, "int"),
    "rsi_entry": (20.0, 45.0, "float"),
    "rsi_exit": (50.0, 75.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def indicators(df, trend_ma, rsi_n, rsi_entry, rsi_exit, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma, min_periods=trend_ma).mean()
    rsi = _rsi(close, rsi_n)
    midpoint = (high + low) / 2.0

    trend_intact = close > sma_trend
    pullback_prev = rsi.shift(1) < rsi_entry
    close_above_mid = close > midpoint

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rsi"] = rsi
    out["midpoint"] = midpoint
    out["trend_intact"] = trend_intact
    out["pullback_prev"] = pullback_prev
    out["close_above_mid"] = close_above_mid
    return out


def generate_signals(df, trend_ma, rsi_n, rsi_entry, rsi_exit, hold_max):
    ind = indicators(df, trend_ma, rsi_n, rsi_entry, rsi_exit, hold_max)

    close = df["close"]
    sma_trend = ind["sma_trend"]
    rsi = ind["rsi"]

    entries_raw = ind["trend_intact"] & ind["pullback_prev"] & ind["close_above_mid"]

    valid = sma_trend.notna() & rsi.notna()
    entries_raw = entries_raw & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_trend.to_numpy()
    rsi_arr = rsi.to_numpy()

    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_held = 0
                entries_out[i] = True
        else:
            bars_held += 1
            trend_broken = np.isnan(sma_arr[i]) or (close_arr[i] < sma_arr[i])
            rsi_exit_hit = (not np.isnan(rsi_arr[i])) and (rsi_arr[i] > rsi_exit)
            time_exit = bars_held >= hold_max

            if trend_broken or rsi_exit_hit or time_exit:
                exits_out[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits