import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "atr_mult": (0.2, 1.0, "float"),
    "max_hold_bars": (1, 4, "int"),
}


def indicators(df, atr_period, atr_mult, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    date = df.index.normalize()
    day_open = close.groupby(date).transform("first")

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    daily_tr = tr.groupby(date).transform("max")
    daily_atr = daily_tr.rolling(atr_period, min_periods=atr_period).mean()

    bar_return = close.pct_change()
    day_return = close / day_open - 1.0

    threshold = -atr_mult * (daily_atr / day_open)

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["day_return"] = day_return
    out["daily_atr"] = daily_atr
    out["threshold"] = threshold
    out["weekday"] = df.index.dayofweek
    return out


def generate_signals(df, atr_period, atr_mult, max_hold_bars):
    ind = indicators(df, atr_period, atr_mult, max_hold_bars)

    date = df.index.normalize()
    is_last_bar_of_day = date != date.to_series().shift(-1).values
    is_last_bar_of_day = pd.Series(is_last_bar_of_day, index=df.index)

    is_thu_fri = ind["weekday"].isin([3, 4])

    entries = (
        is_last_bar_of_day
        & is_thu_fri
        & (ind["bar_return"] < 0)
        & (ind["day_return"] < ind["threshold"])
        & ind["threshold"].notna()
    )

    n = len(df)
    is_first_bar_of_day = date != pd.Series(date, index=df.index).shift(1).values
    is_first_bar_of_day = pd.Series(is_first_bar_of_day, index=df.index)
    is_first_bar_of_day.iloc[0] = True

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    first_bar_np = is_first_bar_of_day.to_numpy()

    for idx in entry_idx:
        exit_idx = None
        for j in range(idx + 1, n):
            if first_bar_np[j]:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = min(idx + max_hold_bars, n - 1)
        else:
            exit_idx = min(exit_idx, idx + max_hold_bars)
        exits.iloc[exit_idx] = True

    return entries, exits