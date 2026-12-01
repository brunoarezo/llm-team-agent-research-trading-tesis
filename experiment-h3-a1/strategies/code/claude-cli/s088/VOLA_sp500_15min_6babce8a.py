import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_bars": (10, 60, "int"),
    "act_mult": (1.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "rng_mult": (1.0, 3.0, "float"),
    "exit_ma": (5, 40, "int"),
}


def indicators(df, act_bars, act_mult, atr_n, rng_mult, exit_ma):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    vol_ma = volume.rolling(act_bars, min_periods=act_bars).mean()
    act = volume / vol_ma

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    rng = (high - low) / atr

    bar_range = (high - low)
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    bar_return = close - close.shift(1)

    exit_ma_series = close.rolling(exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["atr"] = atr
    out["rng"] = rng
    out["close_pos"] = close_pos
    out["bar_return"] = bar_return
    out["exit_ma"] = exit_ma_series
    out["act_thr"] = act_mult
    out["rng_thr"] = rng_mult

    return out


def generate_signals(df, act_bars, act_mult, atr_n, rng_mult, exit_ma):
    ind = indicators(df, act_bars, act_mult, atr_n, rng_mult, exit_ma)

    high = df["high"]
    close = df["close"]

    entries = (
        (ind["act"] > act_mult)
        & (ind["rng"] > rng_mult)
        & (ind["close_pos"] < 0.33)
        & (ind["bar_return"] < 0)
    ).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    exit_ma_arr = ind["exit_ma"].to_numpy()

    hold_max = act_bars

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_high = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            cond_break = close_arr[i] > entry_bar_high
            cond_ma = (
                not np.isnan(exit_ma_arr[i]) and close_arr[i] > exit_ma_arr[i]
            )
            cond_time = bars_since_entry >= hold_max

            if cond_break or cond_ma or cond_time:
                exits_arr[i] = True
                in_position = False
                entry_bar_high = np.nan
                bars_since_entry = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_bar_high = high_arr[i]
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits