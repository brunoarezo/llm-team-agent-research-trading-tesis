import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (40, 200, "int"),
    "k": (0.8, 2.5, "float"),
    "H": (12, 72, "int"),
    "atr_period": (10, 40, "int"),
    "stop_mult": (0.5, 2.2, "float"),
}


def indicators(df, N, k, H, atr_period, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rolling_mean = close.rolling(window=N, min_periods=N).mean()
    returns = close.pct_change()
    std_returns = returns.rolling(window=N, min_periods=N).std()
    window_vol = std_returns * np.sqrt(N)
    price_std = (window_vol * rolling_mean).replace(0, np.nan)
    z = (close - rolling_mean) / price_std

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    close_position = close - (low + 0.25 * bar_range)

    out = pd.DataFrame(index=df.index)
    out["z"] = z
    out["rolling_mean"] = rolling_mean
    out["price_std"] = price_std
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_position"] = close_position
    return out


def generate_signals(df, N, k, H, atr_period, stop_mult):
    ind = indicators(df, N, k, H, atr_period, stop_mult)
    z = ind["z"]
    true_range = ind["true_range"]
    atr_prev = ind["atr_prev"]
    close_position = ind["close_position"]
    close = df["close"]

    entry_condition = (
        (z < -k)
        & (close_position > 0)
        & (true_range <= 2.5 * atr_prev)
        & z.notna()
        & atr_prev.notna()
    )

    n = len(df)
    ec = entry_condition.values
    zv = z.values
    cv = close.values
    atrv = atr_prev.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if ec[i]:
                in_position = True
                entry_price = cv[i]
                entry_atr = atrv[i]
                bars_in_trade = 0
                entries_arr[i] = True
        else:
            bars_in_trade += 1
            stop_price = entry_price - stop_mult * entry_atr
            hit_stop = (not np.isnan(stop_price)) and cv[i] <= stop_price
            hit_meanrev = (not np.isnan(zv[i])) and zv[i] >= 0
            hit_time = bars_in_trade >= H

            if hit_stop or hit_meanrev or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits