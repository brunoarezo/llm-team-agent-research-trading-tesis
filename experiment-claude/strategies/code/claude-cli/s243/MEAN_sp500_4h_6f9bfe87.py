import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (30, 120, "int"),
    "slope_n": (5, 25, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 28, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_long, slope_n, pullback_atr, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long).mean()
    sma_long_slope = sma_long - sma_long.shift(slope_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    rolling_high = high.rolling(ma_long).max()
    rolling_high_prev = rolling_high.shift(1)

    pullback_distance = rolling_high_prev - close
    pullback_threshold = pullback_atr * atr

    trend_up = (close > sma_long) & (sma_long_slope > 0)
    pulled_back = pullback_distance >= pullback_threshold
    turn_up = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_long_slope"] = sma_long_slope
    out["atr"] = atr
    out["rolling_high_prev"] = rolling_high_prev
    out["pullback_distance"] = pullback_distance
    out["pullback_threshold"] = pullback_threshold
    out["trend_up"] = trend_up.astype(float)
    out["pulled_back"] = pulled_back.astype(float)
    out["turn_up"] = turn_up.astype(float)

    return out


def generate_signals(df, ma_long, slope_n, pullback_atr, atr_period, hold_max):
    ind = indicators(df, ma_long, slope_n, pullback_atr, atr_period, hold_max)
    close = df["close"]

    entries_raw = (
        (ind["trend_up"] > 0)
        & (ind["pulled_back"] > 0)
        & (ind["turn_up"] > 0)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_high_target = np.nan
    close_vals = close.values
    sma_vals = ind["sma_long"].values
    rolling_high_prev_vals = ind["rolling_high_prev"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_high_target = rolling_high_prev_vals[i]
        else:
            bars_in_trade += 1
            sma_now = sma_vals[i]
            c = close_vals[i]

            exit_now = False
            if not np.isnan(entry_high_target) and c > entry_high_target:
                exit_now = True
            if not np.isnan(sma_now) and c < sma_now:
                exit_now = True
            if bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_high_target = np.nan

    return entries, exits