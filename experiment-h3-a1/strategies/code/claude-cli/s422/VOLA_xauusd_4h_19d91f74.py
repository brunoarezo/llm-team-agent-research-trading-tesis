import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),
    "pct_exp": (0.6, 0.95, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, n_vol, pct_exp, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ret = close.pct_change()

    realized_vol = ret.rolling(n_vol).std()

    vol_percentile = realized_vol.rolling(500, min_periods=n_vol).apply(
        lambda x: (x <= x.iloc[-1]).mean(), raw=False
    )

    vol_median_500 = realized_vol.rolling(500, min_periods=n_vol).median()

    cum_ret = close.pct_change(n_vol)

    roll_high = high.rolling(n_vol).max()
    roll_low = low.rolling(n_vol).min()
    midpoint = (roll_high + roll_low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["vol_median_500"] = vol_median_500
    out["cum_ret"] = cum_ret
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["midpoint"] = midpoint
    out["bull_bar"] = close > open_

    return out


def generate_signals(df, n_vol, pct_exp, hold_bars):
    ind = indicators(df, n_vol, pct_exp, hold_bars)
    close = df["close"]

    expansion = ind["vol_percentile"] >= pct_exp
    seller_origin = ind["cum_ret"] < 0
    absorption = close >= ind["midpoint"]
    bull_close = ind["bull_bar"]

    entries = expansion & seller_origin & absorption & bull_close
    entries = entries.fillna(False)

    vol_cooled = ind["realized_vol"] < ind["vol_median_500"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    vol_cooled_arr = vol_cooled.to_numpy()
    roll_low_arr = ind["roll_low"].to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        invalidation_level = roll_low_arr[i]
        exit_pos = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, n):
            cooled = bool(vol_cooled_arr[j]) if not pd.isna(vol_cooled_arr[j]) else False
            invalidated = close_arr[j] < invalidation_level
            if cooled or invalidated:
                exit_pos = j
                break
            if j >= max_j:
                exit_pos = max_j
                break
        if exit_pos is None:
            exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits