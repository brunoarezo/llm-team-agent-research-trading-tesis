import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (15, 100, "int"),
    "semivar_ratio_min": (0.5, 0.75, "float"),
    "confirm_bars": (1, 5, "int"),
    "hold_bars": (4, 35, "int"),
}


def _downside_semivar_ratio(returns, lookback):
    neg_sq = (returns.clip(upper=0.0)) ** 2
    total_sq = returns ** 2
    sum_neg = neg_sq.rolling(lookback, min_periods=lookback).sum()
    sum_total = total_sq.rolling(lookback, min_periods=lookback).sum()
    ratio = sum_neg / sum_total.replace(0.0, np.nan)
    return ratio


def indicators(df, lookback, semivar_ratio_min, confirm_bars, hold_bars):
    close = df["close"]
    returns = close.pct_change()

    semivar_ratio = _downside_semivar_ratio(returns, lookback)

    rolling_max_confirm = close.rolling(confirm_bars, min_periods=confirm_bars).max()
    confirm_above_recent_max = close > rolling_max_confirm.shift(1)

    out = pd.DataFrame(index=df.index)
    out["returns"] = returns
    out["semivar_ratio"] = semivar_ratio
    out["confirm_above_recent_max"] = confirm_above_recent_max.astype(float)
    return out


def generate_signals(df, lookback, semivar_ratio_min, confirm_bars, hold_bars):
    ind = indicators(df, lookback, semivar_ratio_min, confirm_bars, hold_bars)
    semivar_ratio = ind["semivar_ratio"]
    confirm_above_recent_max = ind["confirm_above_recent_max"] > 0.5

    entry_condition = (semivar_ratio > semivar_ratio_min) & confirm_above_recent_max
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    semivar_vals = semivar_ratio.values
    entry_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            current_ratio = semivar_vals[i]
            ratio_normalized = (not np.isnan(current_ratio)) and current_ratio < 0.45
            time_exit = bars_since_entry >= hold_bars
            if ratio_normalized or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

    return entries, exits