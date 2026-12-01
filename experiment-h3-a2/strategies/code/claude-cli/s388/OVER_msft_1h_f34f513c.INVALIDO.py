import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (-0.03, 0.03, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, umbral_debilidad, hold_bars):
    dates = pd.Series(df.index.date, index=df.index)

    day_open = df.groupby(dates)["open"].transform("first")
    session_return = df["close"] / day_open - 1.0

    dates_arr = dates.values
    next_dates = np.empty_like(dates_arr)
    next_dates[:-1] = dates_arr[1:]
    next_dates[-1] = dates_arr[-1]
    is_last_bar_of_day = pd.Series(dates_arr != next_dates, index=df.index)
    if len(is_last_bar_of_day) > 0:
        is_last_bar_of_day.iloc[-1] = False

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "session_return": session_return,
            "is_last_bar_of_day": is_last_bar_of_day.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_debilidad, hold_bars):
    ind = indicators(df, umbral_debilidad, hold_bars)

    is_last_bar = ind["is_last_bar_of_day"] > 0.5
    session_return = ind["session_return"]

    entries = is_last_bar & (session_return < umbral_debilidad)
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars, fill_value=False)
    exits = exits.astype(bool)

    entries = entries & ~exits

    return entries, exits