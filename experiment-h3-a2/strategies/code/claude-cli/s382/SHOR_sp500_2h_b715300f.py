import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "vol_len": (10, 60, "int"),
    "trend_len": (20, 150, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, n_down, k_sigma, vol_len, trend_len, hold_max):
    close = df["close"]

    down_streak = (close < close.shift(1)).astype(int)
    streak_id = (down_streak == 0).cumsum()
    consec_down = down_streak.groupby(streak_id).cumsum()

    ret = close.pct_change()
    vol = ret.rolling(vol_len).std().shift(1)

    n_down_int = int(round(n_down))
    close_n_ago = close.shift(n_down_int)
    cum_drop = (close_n_ago - close) / close_n_ago

    sma_trend = close.rolling(trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["consec_down"] = consec_down
    out["vol"] = vol
    out["cum_drop"] = cum_drop
    out["drop_threshold"] = k_sigma * vol
    out["sma_trend"] = sma_trend
    out["above_trend"] = close > sma_trend

    return out


def generate_signals(df, n_down, k_sigma, vol_len, trend_len, hold_max):
    close = df["close"]
    ind = indicators(df, n_down, k_sigma, vol_len, trend_len, hold_max)

    n_down_int = int(round(n_down))
    hold_max_int = int(round(hold_max))

    cond_streak = ind["consec_down"] >= n_down_int
    cond_drop = ind["cum_drop"] > ind["drop_threshold"]
    cond_trend = ind["above_trend"]

    raw_entry = (cond_streak & cond_drop & cond_trend).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_held = 0

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > entry_price or bars_held >= hold_max_int:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            bars_held = 0

    return entries, exits