import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "n_week": (10, 80, "int"),
    "hold_max": (6, 48, "int"),
    "reentry_hour": (2, 14, "int"),
}


def _friday_close_anchor(df):
    """Para cada barra, devuelve el precio de cierre del viernes 21:00 UTC
    de la semana en curso (o de la última disponible), usando solo datos
    ya observados (forward-fill de eventos pasados)."""
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour
    is_anchor = (dow == 4) & (hour == 21)
    anchor_price = pd.Series(np.where(is_anchor, df["close"].to_numpy(), np.nan), index=idx)
    anchor_price = anchor_price.ffill()
    return anchor_price


def indicators(df, k, n_week, hold_max, reentry_hour):
    close = df["close"]
    dow = df.index.dayofweek
    hour = df.index.hour

    anchor = _friday_close_anchor(df)
    cum_ret_from_friday = (close / anchor) - 1.0

    ret = close.pct_change()
    weekday_mask = pd.Series(dow < 5, index=df.index)
    ret_weekday_only = ret.where(weekday_mask)
    vol_prev_week = ret_weekday_only.rolling(n_week, min_periods=max(5, n_week // 3)).std()
    vol_prev_week = vol_prev_week.shift(1)

    is_weekend = pd.Series(dow >= 5, index=df.index)
    is_monday = pd.Series(dow == 0, index=df.index)
    is_reentry_bar = is_monday & (hour >= reentry_hour)

    low_prev = df["low"].shift(1)
    bounce = df["close"] > low_prev

    threshold = -k * vol_prev_week

    out = pd.DataFrame(index=df.index)
    out["cum_ret_from_friday"] = cum_ret_from_friday
    out["vol_prev_week"] = vol_prev_week
    out["threshold"] = threshold
    out["is_weekend"] = is_weekend
    out["is_reentry_bar"] = is_reentry_bar
    out["bounce"] = bounce
    return out


def generate_signals(df, k, n_week, hold_max, reentry_hour):
    ind = indicators(df, k, n_week, hold_max, reentry_hour)

    cum_ret = ind["cum_ret_from_friday"]
    threshold = ind["threshold"]
    is_weekend = ind["is_weekend"]
    is_reentry_bar = ind["is_reentry_bar"]
    bounce = ind["bounce"]

    valid = cum_ret.notna() & threshold.notna()
    raw_entry = is_weekend & valid & (cum_ret < threshold) & bounce

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    is_reentry_arr = is_reentry_bar.to_numpy()
    cum_ret_arr = cum_ret.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            cr = cum_ret_arr[i]
            reverted = (not np.isnan(cr)) and (cr >= 0.0)
            timed_out = bars_held >= hold_max
            reopen = bool(is_reentry_arr[i])

            if reverted or timed_out or reopen:
                exits[i] = True
                in_position = False
                bars_held = 0
            continue

        if raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits