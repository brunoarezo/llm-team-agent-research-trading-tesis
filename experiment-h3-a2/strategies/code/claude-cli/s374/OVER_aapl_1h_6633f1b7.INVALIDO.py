import pandas as pd

PARAM_SPACE = {
    "day_ret_floor": (0.01, 0.15, "float"),
    "entry_hour": (14, 16, "int"),
    "exit_hour": (8, 11, "int"),
}


def indicators(df, day_ret_floor, entry_hour, exit_hour):
    idx = df.index
    day = idx.normalize()

    day_open = df.groupby(day)["open"].transform("first")
    day_return = df["close"] / day_open - 1.0

    hour = idx.hour
    is_last_bar = pd.Series((hour == entry_hour).astype(float), index=df.index)
    is_first_bar = pd.Series((hour == exit_hour).astype(float), index=df.index)

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "day_return": day_return,
            "is_last_bar": is_last_bar,
            "is_first_bar": is_first_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, day_ret_floor, entry_hour, exit_hour):
    ind = indicators(df, day_ret_floor, entry_hour, exit_hour)

    last_bar = ind["is_last_bar"] == 1.0
    first_bar = ind["is_first_bar"] == 1.0

    not_crash = ind["day_return"] > -day_ret_floor

    entries = (last_bar & not_crash).fillna(False).astype(bool)
    exits = first_bar.fillna(False).astype(bool)

    return entries, exits