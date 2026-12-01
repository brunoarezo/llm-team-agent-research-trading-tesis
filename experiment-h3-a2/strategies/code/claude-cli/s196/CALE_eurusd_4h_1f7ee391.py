import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (3, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_bars, k, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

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
    atr_shifted = atr.shift(1)

    iso = df.index.isocalendar()
    week_id = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    week_id = pd.Series(week_id.values, index=df.index)
    new_week = week_id != week_id.shift(1)
    if len(new_week) > 0:
        new_week.iloc[0] = False

    pre_decline_close = close.shift(1 + n_bars)
    ret_price = close.shift(1) - pre_decline_close
    threshold = -k * atr_shifted

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr_shifted
    out["ret_price"] = ret_price
    out["pre_decline_close"] = pre_decline_close
    out["threshold"] = threshold
    out["new_week"] = new_week.astype(float)
    return out


def generate_signals(df, n_bars, k, atr_n, hold_bars):
    ind = indicators(df, n_bars, k, atr_n, hold_bars)

    entries = (
        ind["new_week"].astype(bool)
        & ind["atr"].notna()
        & ind["ret_price"].notna()
        & (ind["ret_price"] < ind["threshold"])
    )
    entries = entries.fillna(False)

    exits_hold = entries.shift(hold_bars).fillna(False).astype(bool)

    level = ind["pre_decline_close"].where(entries)
    level_ffill = level.ffill()
    recovery_exit = (df["close"] >= level_ffill) & level_ffill.notna() & (~entries)

    exits = (exits_hold | recovery_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits