import pandas as pd
import numpy as np

PARAM_SPACE = {
    "desc_min": (0.01, 0.10, "float"),
    "estab_bars": (1, 8, "int"),
    "stop_frac": (0.05, 0.25, "float"),
    "hold_max": (10, 100, "int"),
    "liq_hour": (0, 12, "int"),
}


def _friday_close_series(df):
    dow = df.index.dayofweek  # Monday=0 ... Sunday=6
    is_friday = dow == 4
    friday_close = pd.Series(np.where(is_friday, df["close"].values, np.nan), index=df.index)
    friday_close_ffill = friday_close.ffill()
    return friday_close_ffill


def indicators(df, desc_min, estab_bars, stop_frac, hold_max, liq_hour):
    dow = df.index.dayofweek
    is_weekend = (dow == 5) | (dow == 6)

    friday_close = _friday_close_series(df)

    discount = (df["close"] / friday_close) - 1.0

    rolling_low = df["low"].shift(1).rolling(window=estab_bars, min_periods=estab_bars).min()
    stabilized = df["close"] > rolling_low

    is_monday = dow == 0
    monday_liquidity = is_monday & (df.index.hour >= liq_hour)

    out = pd.DataFrame(index=df.index)
    out["friday_close"] = friday_close
    out["discount"] = discount
    out["is_weekend"] = is_weekend.astype(float)
    out["rolling_low"] = rolling_low
    out["stabilized"] = stabilized.astype(float)
    out["is_monday_liquidity"] = monday_liquidity.astype(float)
    return out


def generate_signals(df, desc_min, estab_bars, stop_frac, hold_max, liq_hour):
    ind = indicators(df, desc_min, estab_bars, stop_frac, hold_max, liq_hour)

    n = len(df)
    friday_close = ind["friday_close"]
    discount = ind["discount"]
    is_weekend = ind["is_weekend"] > 0.5
    stabilized = ind["stabilized"] > 0.5
    monday_liquidity = ind["is_monday_liquidity"] > 0.5

    has_friday_ref = friday_close.notna()

    entry_cond = (
        is_weekend
        & has_friday_ref
        & (discount < -desc_min)
        & stabilized
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = df["close"].to_numpy()
    friday_close_vals = friday_close.to_numpy()
    monday_liq_vals = monday_liquidity.to_numpy()
    entry_cond_vals = entry_cond.to_numpy()

    in_position = False
    entry_idx = -1
    entry_friday_close = np.nan

    for i in range(n):
        if not in_position:
            if i > 0 and entry_cond_vals[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_friday_close = friday_close_vals[i]
        else:
            bars_held = i - entry_idx
            fc = entry_friday_close

            reached_target = (not np.isnan(fc)) and (close_vals[i] >= fc)
            hit_stop = (not np.isnan(fc)) and (close_vals[i] < fc * (1.0 - stop_frac))
            liquidity_back = monday_liq_vals[i]
            max_hold_reached = bars_held >= hold_max

            if reached_target or hit_stop or liquidity_back or max_hold_reached:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_friday_close = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits