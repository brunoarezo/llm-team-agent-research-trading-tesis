import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "down_bars": (2, 6, "int"),
    "vol_lookback": (15, 120, "int"),
    "vol_pct_max": (0.3, 0.7, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, down_bars, vol_lookback, vol_pct_max, hold_bars):
    close = df["close"]

    returns = close.pct_change()
    realized_vol = returns.rolling(vol_lookback).std()

    # Rolling percentile rank of current vol within trailing ~1 year window,
    # using only past and current data (no lookahead).
    year_window = min(len(close), 252)
    vol_rank = realized_vol.rolling(year_window, min_periods=vol_lookback).apply(
        lambda x: (x <= x.iloc[-1]).mean(), raw=False
    )

    sma200 = close.rolling(200).mean()

    down_streak = (close.diff() < 0).astype(int)
    consecutive_down = down_streak.groupby(
        (down_streak != down_streak.shift()).cumsum()
    ).cumsum()
    consecutive_down = consecutive_down.where(down_streak == 1, 0)

    recovery_target = close.rolling(down_bars).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["sma200"] = sma200
    out["consecutive_down"] = consecutive_down
    out["recovery_target"] = recovery_target
    return out


def generate_signals(df, down_bars, vol_lookback, vol_pct_max, hold_bars):
    close = df["close"]
    ind = indicators(df, down_bars, vol_lookback, vol_pct_max, hold_bars)

    cond_down = ind["consecutive_down"] >= down_bars
    cond_vol = ind["vol_rank"] <= vol_pct_max
    cond_trend = close > ind["sma200"]

    entries = (cond_down & cond_vol & cond_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    recovery_vals = ind["recovery_target"].values
    close_vals = close.values

    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        target = recovery_vals[i]
        if not math.isnan(target):
            for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
                if close_vals[j] > target:
                    exit_i = j
                    break
        exits.iloc[exit_i] = True

    return entries, exits