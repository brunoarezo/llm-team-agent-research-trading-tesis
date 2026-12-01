import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (60, 220, "int"),
    "trend_slope_frac": (2, 8, "int"),
    "n_fast": (5, 30, "int"),
    "k_band": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_trend, trend_slope_frac, n_fast, k_band, hold_max):
    close = df["close"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()
    lookback = max(int(n_trend // trend_slope_frac), 1)
    sma_trend_past = sma_trend.shift(lookback)

    sma_fast = close.rolling(n_fast, min_periods=n_fast).mean()
    std_fast = close.rolling(n_fast, min_periods=n_fast).std()
    lower_band = sma_fast - k_band * std_fast

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_past"] = sma_trend_past
    out["sma_fast"] = sma_fast
    out["std_fast"] = std_fast
    out["lower_band"] = lower_band
    out["dist_to_band"] = close - lower_band
    out["stop_level"] = sma_trend * (1 - 0.0)  # placeholder overwritten below not needed
    return out


def generate_signals(df, n_trend, trend_slope_frac, n_fast, k_band, hold_max):
    close = df["close"]
    ind = indicators(df, n_trend, trend_slope_frac, n_fast, k_band, hold_max)

    stop_frac = 0.03

    uptrend = (close > ind["sma_trend"]) & (ind["sma_trend"] > ind["sma_trend_past"])
    pullback = close < ind["lower_band"]

    signal_bar = uptrend & pullback & ind["sma_trend"].notna() & ind["lower_band"].notna()

    entries = signal_bar.shift(1).fillna(False)
    entries &= ~signal_bar.shift(1).shift(1).fillna(False) | True  # no-op safeguard, keep boolean dtype

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_fast_arr = ind["sma_fast"].to_numpy()
    sma_trend_arr = ind["sma_trend"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    stop_ref = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cross_up = (not np.isnan(sma_fast_arr[i])) and (close_arr[i] > sma_fast_arr[i])
            time_stop = bars_in_trade >= hold_max
            trend_invalid = (not np.isnan(stop_ref)) and (close_arr[i] < stop_ref)

            if cross_up or time_stop or trend_invalid:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                stop_ref = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            stop_ref = sma_trend_arr[i] * (1 - stop_frac) if not np.isnan(sma_trend_arr[i]) else np.nan

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits