import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (30, 80, "int"),
    "n_trend": (30, 120, "int"),
    "n_exit": (10, 35, "int"),
    "atr_stop": (2.0, 6.0, "float"),
}


def indicators(df, n_entry, n_trend, n_exit, atr_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_entry = high.rolling(n_entry).max().shift(1)
    donchian_low_exit = low.rolling(n_exit).min().shift(1)
    trend_ma = close.rolling(n_trend).mean()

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
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_ma"] = trend_ma
    out["atr"] = atr
    out["atr_stop_mult"] = atr_stop
    return out


def generate_signals(df, n_entry, n_trend, n_exit, atr_stop):
    close = df["close"]
    ind = indicators(df, n_entry, n_trend, n_exit, atr_stop)

    donchian_high_entry = ind["donchian_high_entry"]
    donchian_low_exit = ind["donchian_low_exit"]
    trend_ma = ind["trend_ma"]
    atr = ind["atr"]

    entries = (close > donchian_high_entry) & (close > trend_ma)
    entries = entries.fillna(False)

    channel_exit = close < donchian_low_exit
    channel_exit = channel_exit.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = np.nan

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    entries_vals = entries.to_numpy()
    channel_exit_vals = channel_exit.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_vals[i] > running_max:
                running_max = close_vals[i]

            atr_val = atr_vals[i]
            stop_hit = False
            if not np.isnan(atr_val):
                stop_level = running_max - atr_stop * atr_val
                if close_vals[i] < stop_level:
                    stop_hit = True

            if channel_exit_vals[i] or stop_hit:
                exits_vals[i] = True
                in_position = False
                running_max = np.nan
            elif entries_vals[i]:
                running_max = max(running_max, close_vals[i])
        else:
            if entries_vals[i]:
                in_position = True
                running_max = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits