import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_don": (35, 80, "int"),
    "n_slope": (100, 300, "int"),
    "n_exit": (10, 35, "int"),
    "k_atr": (2.0, 6.0, "float"),
}


def indicators(df, n_don, n_slope, n_exit, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(n_don).max()
    donchian_low_exit = low.shift(1).rolling(n_exit).min()

    sma_slope = close.rolling(n_slope).mean()
    lag = max(n_slope // 4, 1)
    sma_slope_lag = sma_slope.shift(lag)
    slope_positive = sma_slope - sma_slope_lag

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_slope"] = sma_slope
    out["sma_slope_lag"] = sma_slope_lag
    out["slope_diff"] = slope_positive
    out["atr"] = atr
    return out


def generate_signals(df, n_don, n_slope, n_exit, k_atr):
    close = df["close"]

    ind = indicators(df, n_don, n_slope, n_exit, k_atr)
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    slope_diff = ind["slope_diff"]
    atr = ind["atr"]

    prev_close = close.shift(1)
    breakout_up = (prev_close > donchian_high.shift(1)) & (close > donchian_high)
    slope_ok = slope_diff.shift(1) > 0

    entries = breakout_up & slope_ok
    entries = entries.fillna(False)

    channel_exit = close < donchian_low_exit
    channel_exit = channel_exit.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_price = np.nan
    stop_price = np.nan

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values
    channel_exit_vals = channel_exit.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                a = atr_vals[i]
                if np.isnan(a):
                    a = 0.0
                stop_price = entry_price - k_atr * a
        else:
            stop_hit = close_vals[i] < stop_price
            if channel_exit_vals[i] or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan

    return entries, exits