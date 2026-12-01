import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 40, "int"),
    "chand_mult": (1.5, 5.0, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (20, 150, "int"),
}


def indicators(df, break_n, chand_mult, atr_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Máximo de ruptura: máximo de las últimas break_n barras, excluyendo la actual.
    donchian_high = high.rolling(window=break_n, min_periods=break_n).max().shift(1)

    # Canal largo (4 * break_n barras), también excluyendo la barra actual.
    long_window = 4 * break_n
    channel_max_long = high.rolling(window=long_window, min_periods=long_window).max().shift(1)
    channel_min_long = low.rolling(window=long_window, min_periods=long_window).min().shift(1)
    channel_mean_long = (channel_max_long + channel_min_long) / 2.0

    # ATR causal (usa solo datos hasta la barra actual).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["channel_mean_long"] = channel_mean_long
    out["atr"] = atr
    return out


def generate_signals(df, break_n, chand_mult, atr_n, hold_max):
    ind = indicators(df, break_n, chand_mult, atr_n, hold_max)

    close_vals = df["close"].values
    high_vals = df["high"].values
    donchian_vals = ind["donchian_high"].values
    mean_vals = ind["channel_mean_long"].values
    atr_vals = ind["atr"].values

    valid_vals = (
        ind["donchian_high"].notna()
        & ind["channel_mean_long"].notna()
        & ind["atr"].notna()
    ).values

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    highest_since_entry = -np.inf
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if high_vals[i] > highest_since_entry:
                highest_since_entry = high_vals[i]

            if not np.isnan(atr_vals[i]):
                chand_stop = highest_since_entry - chand_mult * atr_vals[i]
            else:
                chand_stop = -np.inf

            if close_vals[i] < chand_stop or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                highest_since_entry = -np.inf
                bars_in_trade = 0
                continue

        if not in_position and valid_vals[i]:
            if close_vals[i] > donchian_vals[i] and close_vals[i] > mean_vals[i]:
                entries_arr[i] = True
                in_position = True
                highest_since_entry = high_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits