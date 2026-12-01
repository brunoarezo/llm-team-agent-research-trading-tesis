import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (80, 300, "int"),
    "pull_n": (5, 30, "int"),
    "rsi_th": (25.0, 50.0, "float"),
    "vol_k": (0.8, 1.8, "float"),
    "hold_max": (5, 60, "int"),
}


def _rsi(close, length):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def _atr(high, low, close, length):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    return atr


def indicators(df, trend_n, pull_n, rsi_th, vol_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_pull = close.rolling(pull_n, min_periods=pull_n).mean()
    rsi14 = _rsi(close, 14)
    atr14 = _atr(high, low, close, 14)
    atr_mean100 = atr14.rolling(100, min_periods=100).mean()

    uptrend = close > sma_trend
    below_pull = close < sma_pull
    was_above_pull = close.shift(1) >= sma_pull.shift(1)
    pullback_cross = below_pull & was_above_pull
    rsi_dip = rsi14 < rsi_th
    vol_contained = atr14 < (vol_k * atr_mean100)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_pull"] = sma_pull
    out["rsi14"] = rsi14
    out["atr14"] = atr14
    out["atr_mean100"] = atr_mean100
    out["uptrend"] = uptrend.astype(float)
    out["pullback_cross"] = pullback_cross.astype(float)
    out["rsi_dip"] = rsi_dip.astype(float)
    out["vol_contained"] = vol_contained.astype(float)
    return out


def generate_signals(df, trend_n, pull_n, rsi_th, vol_k, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, pull_n, rsi_th, vol_k, hold_max)

    uptrend = ind["uptrend"] > 0.5
    pullback_cross = ind["pullback_cross"] > 0.5
    rsi_dip = ind["rsi_dip"] > 0.5
    vol_contained = ind["vol_contained"] > 0.5

    retrace_trigger = pullback_cross | rsi_dip
    entry_cond = uptrend & retrace_trigger & vol_contained

    sma_pull = ind["sma_pull"]
    atr14 = ind["atr14"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    stop_price = np.nan

    close_vals = close.values
    sma_pull_vals = sma_pull.values
    atr_vals = atr14.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if bool(entry_cond_vals[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_price = close_vals[i]
                atr_i = atr_vals[i]
                if np.isnan(atr_i):
                    atr_i = 0.0
                stop_price = entry_price - 2.5 * atr_i
        else:
            bars_in_trade += 1
            px = close_vals[i]
            sma_p = sma_pull_vals[i]

            resolved = (not np.isnan(sma_p)) and (px > sma_p)
            stopped = (not np.isnan(stop_price)) and (px < stop_price)
            timed_out = bars_in_trade >= hold_max

            if resolved or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
                stop_price = np.nan

    return entries, exits