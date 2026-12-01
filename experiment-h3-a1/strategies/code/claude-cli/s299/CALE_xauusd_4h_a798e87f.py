import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 1, "int"),
    "filter_n": (5, 40, "int"),
    "hold_bars": (3, 9, "int"),
    "last_n": (5, 40, "int"),
}


def indicators(df, entry_dow, filter_n, hold_bars, last_n):
    close = df["close"]
    high = df["high"]

    ema_filter = close.ewm(span=filter_n, adjust=False).mean()
    prior_range_high = high.shift(1).rolling(window=last_n, min_periods=last_n).max()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ema_filter"] = ema_filter
    out["prior_range_high"] = prior_range_high
    out["dow"] = dow
    return out


def generate_signals(df, entry_dow, filter_n, hold_bars, last_n):
    close = df["close"]
    high = df["high"]

    ema_filter = close.ewm(span=filter_n, adjust=False).mean()
    prior_range_high = high.shift(1).rolling(window=last_n, min_periods=last_n).max()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    # Primera barra de cada día
    is_first_bar_of_day = date != date.shift(1)

    # Cierre de la última barra del día hábil anterior, disponible en la
    # primera barra del día actual (usa solo información ya cerrada).
    prev_day_last_close = close.shift(1)
    prev_day_last_ema = ema_filter.shift(1)
    cheap_condition = prev_day_last_close < prev_day_last_ema

    entries = (
        is_first_bar_of_day
        & (dow == entry_dow)
        & cheap_condition
    ).fillna(False)

    entries = entries & prior_range_high.notna()

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)

    for i in entry_idx:
        time_exit_idx = i + hold_bars
        range_hit_idx = None

        end_search = min(time_exit_idx, n - 1)
        for j in range(i + 1, end_search + 1):
            if close.iloc[j] > prior_range_high.iloc[i]:
                range_hit_idx = j
                break

        if range_hit_idx is not None:
            exits.iloc[range_hit_idx] = True
        elif time_exit_idx < n:
            exits.iloc[time_exit_idx] = True
        else:
            exits.iloc[n - 1] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits