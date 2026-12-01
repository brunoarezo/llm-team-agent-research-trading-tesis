import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (100, 400, "int"),
    "look_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "drop_atr": (1.5, 5.0, "float"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, trend_n, look_n, atr_n, drop_atr, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    roll_max_close = close.rolling(look_n, min_periods=look_n).max()

    drop = roll_max_close - close
    drop_norm = drop / atr

    is_uptrend = close > sma_trend
    bullish_bar = (close > open_) & (close > prev_close)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "roll_max_close": roll_max_close,
            "drop_norm": drop_norm,
            "is_uptrend": is_uptrend.astype(float),
            "bullish_bar": bullish_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, look_n, atr_n, drop_atr, stop_atr):
    ind = indicators(df, trend_n, look_n, atr_n, drop_atr, stop_atr)
    close = df["close"]

    valid = ind["sma_trend"].notna() & ind["atr"].notna() & ind["roll_max_close"].notna()

    entry_cond = (
        (ind["is_uptrend"] > 0.5)
        & (ind["drop_norm"] >= drop_atr)
        & (ind["bullish_bar"] > 0.5)
        & valid
    )

    entries = entry_cond.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_target = ind["roll_max_close"]
    atr_vals = ind["atr"]

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_level = np.nan
    hold_max = trend_n  # placeholder, overwritten below per-entry using look_n-based horizon

    close_vals = close.values
    entries_vals = entries.values
    target_vals = entry_target.values
    atr_arr = atr_vals.values

    # hold_max se define en función de look_n para mantener coherencia temporal
    hold_bars = max(look_n * 3, atr_n * 3)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                target_level = target_vals[i]
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * atr_arr[entry_idx] if not np.isnan(atr_arr[entry_idx]) else -np.inf

            hit_target = close_vals[i] > target_level if not np.isnan(target_level) else False
            hit_time = bars_held >= hold_bars
            hit_stop = close_vals[i] < stop_level

            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_level = np.nan

    return entries, exits