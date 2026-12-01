import numpy as np
import pandas as pd

PARAM_SPACE = {
    "sma_long_n": (100, 220, "int"),
    "slope_n": (10, 40, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_thr": (30.0, 45.0, "float"),
    "hold_max": (20, 80, "int"),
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
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def indicators(df, sma_long_n, slope_n, rsi_n, rsi_thr, hold_max):
    close = df["close"]

    sma_long = close.rolling(sma_long_n, min_periods=sma_long_n).mean()
    sma_long_prev = sma_long.shift(slope_n)
    sma_slope = sma_long - sma_long_prev

    rsi = _rsi(close, rsi_n)

    uptrend = (close > sma_long) & (sma_slope > 0.0)

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_slope"] = sma_slope
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    return out


def generate_signals(df, sma_long_n, slope_n, rsi_n, rsi_thr, hold_max):
    ind = indicators(df, sma_long_n, slope_n, rsi_n, rsi_thr, hold_max)
    close = df["close"]

    uptrend = ind["uptrend"].astype(bool).fillna(False)
    rsi = ind["rsi"]
    sma_long = ind["sma_long"]

    valid = uptrend & rsi.notna() & sma_long.notna()
    entries_raw = valid & (rsi < rsi_thr)

    rsi_exit_raw = rsi > 55.0
    trend_break_raw = close < sma_long

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    rsi_exit_arr = rsi_exit_raw.fillna(False).to_numpy()
    trend_break_arr = trend_break_raw.fillna(False).to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            do_exit = rsi_exit_arr[i] or trend_break_arr[i] or (bars_in_trade >= hold_max)
            if do_exit:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits