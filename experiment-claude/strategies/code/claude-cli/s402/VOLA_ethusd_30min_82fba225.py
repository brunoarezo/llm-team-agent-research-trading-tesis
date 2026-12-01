import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (15, 150, "int"),
    "vol_mult": (1.5, 5.0, "float"),
    "close_pos": (0.4, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_window, vol_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    median_tr = true_range.rolling(vol_window, min_periods=vol_window).median()

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    ratio = true_range / median_tr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["median_tr"] = median_tr
    out["tr_ratio"] = ratio
    out["close_position"] = close_position
    out["bar_return"] = close - open_

    return out


def generate_signals(df, vol_window, vol_mult, close_pos, hold_bars):
    ind = indicators(df, vol_window, vol_mult, close_pos, hold_bars)

    extreme_range = ind["tr_ratio"] > vol_mult
    negative_bar = ind["bar_return"] < 0
    recovered_close = ind["close_position"] > close_pos

    entries = extreme_range & negative_bar & recovered_close
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    tr_below_median = (ind["true_range"] < ind["median_tr"]).fillna(False)

    entry_positions = np.flatnonzero(entries.values)

    for pos in entry_positions:
        exit_pos = None
        time_exit_pos = min(pos + hold_bars, n - 1)

        for j in range(pos + 1, time_exit_pos + 1):
            if tr_below_median.iloc[j]:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = time_exit_pos

        exits.iloc[exit_pos] = True

    return entries, exits