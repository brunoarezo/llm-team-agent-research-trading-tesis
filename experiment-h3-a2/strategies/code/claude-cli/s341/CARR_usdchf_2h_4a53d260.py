import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (150, 450, "int"),
    "trend_lookback": (20, 100, "int"),
    "rsi_len": (7, 25, "int"),
    "rsi_entry": (25.0, 48.0, "float"),
    "hold_max": (15, 60, "int"),
}


def indicators(df, trend_len, trend_lookback, rsi_len, rsi_entry, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_ref = sma_trend.shift(trend_lookback)
    trend_up = sma_trend > sma_trend_ref
    regime_carry = (close > sma_trend) & trend_up

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_len, adjust=False, min_periods=rsi_len).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_len, adjust=False, min_periods=rsi_len).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)

    boll_len = 40
    boll_mult = 1.5
    sma_boll = close.rolling(boll_len).mean()
    std_boll = close.rolling(boll_len).std(ddof=0)
    lower_band = sma_boll - boll_mult * std_boll

    pullback = (rsi < rsi_entry) | (close < lower_band)

    bar_range = (high - low).replace(0.0, np.nan)
    rejection_ratio = (close - low) / bar_range
    rejection_ratio = rejection_ratio.fillna(0.0)
    rejection = rejection_ratio > 0.5

    rsi_exit = rsi_entry + 17.0

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_ref"] = sma_trend_ref
    out["trend_up"] = trend_up.astype(float)
    out["regime_carry"] = regime_carry.astype(float)
    out["rsi"] = rsi
    out["sma_boll"] = sma_boll
    out["lower_band"] = lower_band
    out["pullback"] = pullback.astype(float)
    out["rejection_ratio"] = rejection_ratio
    out["rejection"] = rejection.astype(float)
    out["sma_40"] = sma_boll
    out["rsi_exit_level"] = rsi_exit
    out["stop_low_20"] = low.shift(1).rolling(20).min()

    return out


def generate_signals(df, trend_len, trend_lookback, rsi_len, rsi_entry, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, trend_len, trend_lookback, rsi_len, rsi_entry, hold_max)

    regime_carry = ind["regime_carry"] > 0.5
    pullback = ind["pullback"] > 0.5
    rejection = ind["rejection"] > 0.5

    entries_raw = regime_carry & pullback & rejection
    entries_raw = entries_raw.fillna(False)

    rsi_exit_level = ind["rsi_exit_level"]
    sma_40 = ind["sma_40"]
    stop_low_20 = ind["stop_low_20"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    entries_arr = entries_raw.to_numpy()
    rsi_arr = ind["rsi"].to_numpy()
    close_arr = close.to_numpy()
    rsi_exit_arr = rsi_exit_level.to_numpy()
    sma40_arr = sma_40.to_numpy()
    stop_arr = stop_low_20.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i] and not np.isnan(stop_arr[i]):
                in_position = True
                entry_idx = i
                stop_level = stop_arr[i]
                entries_out[i] = True
        else:
            bars_held = i - entry_idx
            exit_signal = False

            if not np.isnan(rsi_arr[i]) and rsi_arr[i] > rsi_exit_arr[i]:
                exit_signal = True
            if not np.isnan(sma40_arr[i]) and close_arr[i] > sma40_arr[i]:
                exit_signal = True
            if not np.isnan(stop_level) and close_arr[i] < stop_level:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                exits_out[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits