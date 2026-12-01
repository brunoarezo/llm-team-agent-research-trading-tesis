import pandas as pd

PARAM_SPACE = {
    "dow_entry": (0, 6, "int"),
    "hour_entry": (0, 23, "int"),
    "n_prev": (4, 48, "int"),
    "drop_max": (0.005, 0.05, "float"),
    "hold_bars": (12, 96, "int"),
}


def indicators(df, dow_entry, hour_entry, n_prev, drop_max, hold_bars):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    ret_n_prev = df["close"].pct_change(n_prev)
    abs_ret_n_prev = ret_n_prev.abs()

    is_dow_entry = (dow == dow_entry).astype(float)
    is_hour_entry = (hour == hour_entry).astype(float)
    not_crash = (abs_ret_n_prev <= drop_max).astype(float)

    out = pd.DataFrame(
        {
            "dow": dow,
            "hour": hour,
            "ret_n_prev": ret_n_prev,
            "abs_ret_n_prev": abs_ret_n_prev,
            "is_dow_entry": is_dow_entry,
            "is_hour_entry": is_hour_entry,
            "not_crash": not_crash,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dow_entry, hour_entry, n_prev, drop_max, hold_bars):
    ind = indicators(df, dow_entry, hour_entry, n_prev, drop_max, hold_bars)

    entries = (
        (ind["dow"] == dow_entry)
        & (ind["hour"] == hour_entry)
        & ind["ret_n_prev"].notna()
        & (ind["abs_ret_n_prev"] <= drop_max)
    )
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits