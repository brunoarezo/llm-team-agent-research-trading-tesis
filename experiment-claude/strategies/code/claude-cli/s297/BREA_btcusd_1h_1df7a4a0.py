import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (50, 300, "int"),
    "exit_n": (5, 40, "int"),
    "atr_mult": (1.5, 6.0, "float"),
    "hold_max": (24, 336, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)
    trend_sma = close.rolling(trend_n).mean()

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
    out["trend_sma"] = trend_sma
    out["atr"] = atr
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, atr_mult, hold_max):
    close = df["close"]
    ind = indicators(df, donchian_n, trend_n, exit_n, atr_mult, hold_max)

    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    trend_sma = ind["trend_sma"]
    atr = ind["atr"]

    breakout = close > donchian_high
    above_trend = close > trend_sma
    entries = (breakout & above_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    run_up_max = -np.inf

    close_vals = close.values
    donchian_low_vals = donchian_low_exit.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                run_up_max = close_vals[i]
            continue

        # update running max since entry (using current closed bar)
        if close_vals[i] > run_up_max:
            run_up_max = close_vals[i]

        exit_signal = False

        # (a) close below min of last exit_n bars
        dl = donchian_low_vals[i]
        if not np.isnan(dl) and close_vals[i] < dl:
            exit_signal = True

        # (b) trailing stop via ATR from run-up max
        a = atr_vals[i]
        if not np.isnan(a) and close_vals[i] < (run_up_max - atr_mult * a):
            exit_signal = True

        # (c) max holding period
        if (i - entry_idx) >= hold_max:
            exit_signal = True

        if exit_signal:
            exits.iloc[i] = True
            in_position = False
            entry_idx = -1
            run_up_max = -np.inf

    return entries, exits