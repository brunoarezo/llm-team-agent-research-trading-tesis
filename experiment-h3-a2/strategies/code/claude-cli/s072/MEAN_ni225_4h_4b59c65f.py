import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "trend_n": (60, 220, "int"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, ma_n, k, trend_n, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = ma - k * std

    trend_ma = close.rolling(trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["trend_ma"] = trend_ma
    out["atr"] = atr
    out["dist_to_band"] = close - lower_band
    out["above_trend"] = close - trend_ma
    return out


def generate_signals(df, ma_n, k, trend_n, hold_max, stop_atr):
    close = df["close"]
    ind = indicators(df, ma_n, k, trend_n, hold_max, stop_atr)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    trend_ma = ind["trend_ma"]
    atr = ind["atr"]

    long_condition = (close < lower_band) & (close > trend_ma)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr.values
    cond_vals = long_condition.values
    valid_vals = (~ma.isna() & ~trend_ma.isna() & ~atr.isna()).values

    for i in range(len(df)):
        if not in_position:
            if valid_vals[i] and cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf
            hit_target = (not np.isnan(ma_vals[i])) and close_vals[i] > ma_vals[i]
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

    return entries, exits