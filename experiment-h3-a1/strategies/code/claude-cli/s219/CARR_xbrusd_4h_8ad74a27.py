import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slope_len": (10, 60, "int"),
    "slope_look": (5, 40, "int"),
    "min_slope_pct": (0.0, 3.0, "float"),
}


def indicators(df, slope_len, slope_look, min_slope_pct):
    close = df["close"]

    ma = close.rolling(window=slope_len, min_periods=slope_len).mean()
    ma_ref = ma.shift(slope_look)
    slope_pct = (ma / ma_ref - 1.0) * 100.0

    iso = df.index.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=df.index,
    )
    week_id_prev = week_id.shift(1)
    is_new_week = (week_id != week_id_prev) | week_id_prev.isna()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_ref"] = ma_ref
    out["slope_pct"] = slope_pct
    out["is_new_week"] = is_new_week.astype(float)
    out["close_above_ma"] = (close > ma).astype(float)
    return out


def generate_signals(df, slope_len, slope_look, min_slope_pct):
    ind = indicators(df, slope_len, slope_look, min_slope_pct)
    close = df["close"]

    ma = ind["ma"]
    slope_pct = ind["slope_pct"]
    is_new_week = ind["is_new_week"].astype(bool)

    valid = ma.notna() & slope_pct.notna()

    entries = is_new_week & valid & (close > ma) & (slope_pct > min_slope_pct)
    entries = entries.fillna(False).astype(bool)

    exit_early = (close < ma) & ma.notna()
    exits = (is_new_week | exit_early).fillna(False).astype(bool)

    return entries, exits