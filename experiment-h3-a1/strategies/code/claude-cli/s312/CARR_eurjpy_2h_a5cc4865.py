import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "lookback_n": (5, 40, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_n, lookback_n, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    rolling_max_lookback = high.rolling(lookback_n, min_periods=lookback_n).max()

    bar_range = high - low
    recent_range_avg = bar_range.rolling(3, min_periods=3).mean()
    prior_range_avg = bar_range.shift(3).rolling(lookback_n, min_periods=lookback_n).mean()

    pullback_level = rolling_max_lookback - pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["rolling_max_lookback"] = rolling_max_lookback
    out["pullback_level"] = pullback_level
    out["recent_range_avg"] = recent_range_avg
    out["prior_range_avg"] = prior_range_avg
    out["above_sma"] = close > sma
    out["is_pullback"] = close < pullback_level
    out["is_contraction"] = recent_range_avg < prior_range_avg
    out["bull_bar"] = close > df["open"]
    return out


def generate_signals(df, sma_n, lookback_n, pullback_atr, hold_max):
    close = df["close"]
    ind = indicators(df, sma_n, lookback_n, pullback_atr, hold_max)

    entry_cond = (
        ind["above_sma"]
        & ind["is_pullback"]
        & ind["is_contraction"]
        & ind["bull_bar"]
    )
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    exit_target_level = np.nan
    sma_vals = ind["sma"].values
    close_vals = close.values
    entry_cond_vals = entry_cond.values
    rolling_max_prev_vals = ind["rolling_max_lookback"].shift(1).values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                # target level: max of lookback_n bars prior to entry
                exit_target_level = rolling_max_prev_vals[i]
        else:
            bars_held = i - entry_idx
            hit_target = (
                not np.isnan(exit_target_level)
                and close_vals[i] > exit_target_level
            )
            time_stop = bars_held >= hold_max
            broke_regime = (
                not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            )

            if hit_target or time_stop or broke_regime:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                exit_target_level = np.nan

    return entries, exits