import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 20, "int"),
    "drop_atr": (0.1, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_cierre, drop_atr, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_return = close - open_
    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    is_close_hour = (df.index.hour == hora_cierre).astype(float)
    drop_flag = (bar_return < -drop_atr * atr).astype(float)
    lower_third_flag = (close_pos < 0.33).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["is_close_hour"] = is_close_hour
    out["drop_flag"] = drop_flag
    out["lower_third_flag"] = lower_third_flag
    return out


def generate_signals(df, hora_cierre, drop_atr, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_return = close - open_
    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    condition_hour = (
        (df.index.hour == hora_cierre)
        & (bar_return < -drop_atr * atr)
        & (close_pos < 0.33)
    )
    condition_hour = condition_hour.fillna(False)

    entries = condition_hour.shift(1, fill_value=False)
    entries = entries.fillna(False).astype(bool)

    grp = entries.cumsum()
    bars_since_entry = df.groupby(grp).cumcount()

    high_at_entry = high.where(entries)
    entry_high = high_at_entry.groupby(grp).ffill()

    has_open_trade = grp > 0
    time_exit = bars_since_entry >= hold_bars
    breakout_exit = close > entry_high

    exits = (time_exit | breakout_exit.fillna(False)) & has_open_trade
    exits = exits.fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits