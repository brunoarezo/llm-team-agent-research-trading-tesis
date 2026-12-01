import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),
    "hold_bars": (4, 18, "int"),
    "trend_n": (20, 100, "int"),
    "calm_n": (5, 30, "int"),
    "calm_mult": (0.5, 2.0, "float"),
}


def indicators(df, entry_dow, hold_bars, trend_n, calm_n, calm_mult):
    close = df["close"]

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    ret_abs = close.pct_change().abs()
    recent_move = ret_abs.rolling(calm_n, min_periods=calm_n).sum()
    hist_avg_move = ret_abs.rolling(100, min_periods=100).mean() * calm_n

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_dow = dow == entry_dow
    is_first_bar_of_day = is_target_dow & (dow != dow.shift(1))

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["recent_move"] = recent_move
    out["hist_avg_move"] = hist_avg_move
    out["calm_threshold"] = hist_avg_move * calm_mult
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["above_trend"] = (close > trend_ma).astype(float)

    return out


def generate_signals(df, entry_dow, hold_bars, trend_n, calm_n, calm_mult):
    close = df["close"]
    ind = indicators(df, entry_dow, hold_bars, trend_n, calm_n, calm_mult)

    above_trend = close > ind["trend_ma"]
    is_calm = ind["recent_move"] < ind["calm_threshold"]
    valid_data = ind["trend_ma"].notna() & ind["hist_avg_move"].notna() & ind["recent_move"].notna()

    entries = (ind["is_first_bar_of_day"].astype(bool)) & above_trend & is_calm & valid_data

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    below_trend = ~above_trend

    for i in entry_idx:
        fixed_exit = i + hold_bars
        j_stop = None
        upper = min(fixed_exit, n - 1)
        for j in range(i + 1, upper + 1):
            if below_trend.iloc[j]:
                j_stop = j
                break
        if j_stop is not None:
            exits.iloc[j_stop] = True
        elif fixed_exit < n:
            exits.iloc[fixed_exit] = True
        else:
            exits.iloc[n - 1] = True

    entries = entries & (~exits)

    return entries, exits