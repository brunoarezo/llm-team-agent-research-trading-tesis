import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "trend_ma": (20, 200, "int"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, atr_period, drop_atr, vol_mult, trend_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    bar_drop = close - prev_close
    drop_threshold = -drop_atr * atr.shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    vol_sma = volume.rolling(100).mean()
    vol_ratio = volume / vol_sma

    trend_sma = close.rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_drop"] = bar_drop
    out["drop_threshold"] = drop_threshold
    out["close_position"] = close_position
    out["vol_ratio"] = vol_ratio
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, atr_period, drop_atr, vol_mult, trend_ma, hold_max):
    ind = indicators(df, atr_period, drop_atr, vol_mult, trend_ma, hold_max)

    high = df["high"]
    close = df["close"]

    vertical_drop = ind["bar_drop"] < ind["drop_threshold"]
    close_in_lower_third = ind["close_position"] < 0.33
    expanded_activity = ind["vol_ratio"] > vol_mult
    uptrend_intact = close > ind["trend_sma"]

    entry_condition = (
        vertical_drop
        & close_in_lower_third
        & expanded_activity
        & uptrend_intact
    )

    valid = (
        ind["atr"].notna()
        & ind["drop_threshold"].notna()
        & ind["close_position"].notna()
        & ind["vol_ratio"].notna()
        & ind["trend_sma"].notna()
    )

    entries = entry_condition & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_bar_high = np.full(n, np.nan)
    bars_since_entry = np.full(n, np.nan)
    in_position = False
    current_entry_high = np.nan
    bars_held = 0

    close_vals = close.values
    high_vals = high.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > current_entry_high or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                current_entry_high = np.nan
                bars_held = 0
        if not in_position and entries_vals[i]:
            in_position = True
            current_entry_high = high_vals[i]
            bars_held = 0

    return entries, exits