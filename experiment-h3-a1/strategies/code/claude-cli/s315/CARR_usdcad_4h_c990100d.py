import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 100, "int"),
    "atr_n": (7, 28, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "lookback_frac": (2, 6, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_n, atr_n, k_atr, lookback_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    lb = max(2, ma_n // lookback_frac)
    rolling_high = high.rolling(lb).max()

    pullback = rolling_high - close
    pullback_thresh = k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["pullback"] = pullback
    out["pullback_thresh"] = pullback_thresh
    out["uptrend"] = close > sma
    return out


def generate_signals(df, ma_n, atr_n, k_atr, lookback_frac, hold_max):
    ind = indicators(df, ma_n, atr_n, k_atr, lookback_frac, hold_max)

    close = df["close"]
    open_ = df["open"]

    uptrend = ind["uptrend"]
    pulled_back = ind["pullback"] >= ind["pullback_thresh"]
    resumption_bar = close > open_

    entries = (uptrend & pulled_back & resumption_bar).fillna(False)

    resumption_done = close > ind["rolling_high"].shift(1)
    trend_broken = ~uptrend

    exits = (resumption_done | trend_broken).fillna(False)

    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy()
    n = len(df)
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exits_arr[i] or bars_held >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_held = 0

    entries_out = pd.Series(final_entries, index=df.index)
    exits_out = pd.Series(final_exits, index=df.index)
    return entries_out, exits_out