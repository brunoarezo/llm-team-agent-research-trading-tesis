import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "range_mult": (1.1, 3.0, "float"),
    "center_frac": (0.05, 0.30, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, n_atr, range_mult, center_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con datos hasta la barra ANTERIOR (sin usar el TR actual)
    atr = tr.rolling(n_atr).mean().shift(1)

    range_ratio = tr / atr

    bar_range = (high - low).replace(0.0, np.nan)
    mid = (high + low) / 2.0
    close_dev_frac = (close - mid).abs() / bar_range

    bar_return = (close - open_) / open_.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "range_ratio": range_ratio,
            "close_dev_frac": close_dev_frac,
            "bar_return": bar_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, range_mult, center_frac, hold_bars):
    ind = indicators(df, n_atr, range_mult, center_frac, hold_bars)

    signal = (
        (ind["range_ratio"] > range_mult)
        & (ind["close_dev_frac"] < center_frac)
        & (ind["bar_return"] < 0)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    range_ratio = ind["range_ratio"].values
    signal_vals = signal.values

    in_position = False
    signal_high = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if i > 0 and signal_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                signal_high = high[i - 1]
                bars_held = 0

        if in_position:
            bars_held += 1
            rr = range_ratio[i]
            exit_cond = (
                high[i] > signal_high
                or (not np.isnan(rr) and rr < 1.0)
                or bars_held >= hold_bars
            )
            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                signal_high = np.nan
                bars_held = 0

    return entries, exits