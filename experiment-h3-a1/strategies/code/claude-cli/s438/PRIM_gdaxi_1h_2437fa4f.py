import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (13, 19, "int"),
    "open_hour": (5, 11, "int"),
    "min_day_drop": (0.0, 1.2, "float"),
    "stop_atr": (1.0, 10.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, close_hour, open_hour, min_day_drop, stop_atr):
    idx = df.index
    hours = idx.hour
    day = idx.normalize()
    is_business_day = idx.dayofweek < 5

    is_open_bar = is_business_day & (hours == open_hour)
    is_close_bar = is_business_day & (hours == close_hour)

    close_at_open = pd.Series(np.where(is_open_bar, df["close"], np.nan), index=idx)
    close_at_open_day = close_at_open.groupby(day).transform(lambda s: s.ffill())

    day_return_pct = (df["close"] - close_at_open_day) / close_at_open_day * 100.0

    tr = _true_range(df)
    atr = tr.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(index=idx)
    out["close_at_open_day"] = close_at_open_day
    out["day_return_pct"] = day_return_pct
    out["atr"] = atr
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["is_business_day"] = is_business_day
    return out


def generate_signals(df, close_hour, open_hour, min_day_drop, stop_atr):
    ind = indicators(df, close_hour, open_hour, min_day_drop, stop_atr)

    entries = (
        ind["is_close_bar"]
        & ind["day_return_pct"].notna()
        & (ind["day_return_pct"] <= -min_day_drop)
    )
    entries = entries.fillna(False)

    exit_time = ind["is_open_bar"] & ind["is_business_day"]
    exit_time = exit_time.fillna(False)

    entries_vals = entries.to_numpy()
    exit_time_vals = exit_time.to_numpy()
    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    n = len(df)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            if not np.isnan(stop_level) and close_vals[i] <= stop_level:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                continue
            if exit_time_vals[i]:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                continue

        if entries_vals[i] and not in_position:
            in_position = True
            entry_price = close_vals[i]
            a = atr_vals[i]
            if np.isnan(a):
                stop_level = np.nan
            else:
                stop_level = entry_price - stop_atr * a

    exits = pd.Series(exits_vals, index=df.index)
    entries = pd.Series(entries_vals, index=df.index)

    return entries, exits