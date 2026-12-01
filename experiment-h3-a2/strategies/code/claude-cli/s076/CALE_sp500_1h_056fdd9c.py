import pandas as pd

PARAM_SPACE = {
    "entry_hour": (6, 20, "int"),
    "ret_thr": (-0.04, 0.02, "float"),
    "hold_bars": (6, 48, "int"),
}


def indicators(df, entry_hour, ret_thr, hold_bars):
    close = df["close"]

    dayofweek = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_friday = dayofweek == 4
    friday_close = close.where(is_friday)
    friday_close_asof = friday_close.ffill()

    prev_close = close.shift(1)
    prev_friday_close_asof = friday_close_asof.shift(1)

    ret_since_friday = prev_close / prev_friday_close_asof - 1.0

    out = pd.DataFrame(index=df.index)
    out["dayofweek"] = dayofweek
    out["hour"] = hour
    out["friday_close_asof"] = friday_close_asof
    out["ret_since_friday"] = ret_since_friday
    return out


def generate_signals(df, entry_hour, ret_thr, hold_bars):
    ind = indicators(df, entry_hour, ret_thr, hold_bars)

    is_tuesday = ind["dayofweek"] == 1
    is_entry_hour = ind["hour"] == int(round(entry_hour))
    weak_start = ind["ret_since_friday"] < ret_thr

    entries = (is_tuesday & is_entry_hour & weak_start).astype(bool)
    exits = entries.shift(int(hold_bars), fill_value=False).astype(bool)

    return entries, exits