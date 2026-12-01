import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_period": (100, 300, "int"),
    "trend_slope_lb": (10, 40, "int"),
    "rsi_period": (2, 8, "int"),
    "rsi_in": (15.0, 35.0, "float"),
    "hold_max": (8, 25, "int"),
}


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~(avg_gain == 0.0) | (avg_loss != 0.0), 0.0)
    return rsi


def indicators(df, trend_period, trend_slope_lb, rsi_period, rsi_in, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_period, min_periods=trend_period).mean()
    sma_trend_prev = sma_trend.shift(trend_slope_lb)
    sma_rising = sma_trend > sma_trend_prev
    uptrend = (close > sma_trend) & sma_rising

    rsi = _rsi(close, rsi_period)

    was_above_50 = (rsi > 50.0).rolling(10, min_periods=1).max().astype(bool).shift(1).fillna(False)

    pre_entry_high = close.shift(1).rolling(5, min_periods=5).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["sma_rising"] = sma_rising.astype(float)
    out["uptrend"] = uptrend.astype(float)
    out["rsi"] = rsi
    out["was_above_50_recent"] = was_above_50.astype(float)
    out["pre_entry_high"] = pre_entry_high
    return out


def generate_signals(df, trend_period, trend_slope_lb, rsi_period, rsi_in, hold_max):
    close = df["close"]
    ind = indicators(df, trend_period, trend_slope_lb, rsi_period, rsi_in, hold_max)

    rsi = ind["rsi"]
    uptrend = ind["uptrend"].astype(bool)
    was_above_50 = ind["was_above_50_recent"].astype(bool)
    sma_trend = ind["sma_trend"]

    rsi_out = 60.0

    raw_entry = uptrend & (rsi < rsi_in) & was_above_50

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_idx = -1

    close_vals = close.values
    rsi_vals = rsi.values
    sma_vals = sma_trend.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_idx = i
        else:
            bars_in_pos += 1

            target_high = np.nan
            if entry_idx - 5 >= 0:
                target_high = np.max(close_vals[max(0, entry_idx - 5):entry_idx])

            cur_rsi = rsi_vals[i]
            cur_close = close_vals[i]
            cur_sma = sma_vals[i]

            exit_signal = False
            if not np.isnan(cur_rsi) and cur_rsi > rsi_out:
                exit_signal = True
            if not np.isnan(target_high) and cur_close > target_high:
                exit_signal = True
            if bars_in_pos >= hold_max:
                exit_signal = True
            if not np.isnan(cur_sma) and cur_close < cur_sma:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_idx = -1

    return entries, exits