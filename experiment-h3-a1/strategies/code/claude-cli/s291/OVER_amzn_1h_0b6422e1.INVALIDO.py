import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "cierre_debil_umbral": (0.15, 0.5, "float"),
    "rango_mult": (1.2, 4.0, "float"),
    "rango_n": (10, 60, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def _daily_ohlc(df):
    dates = _session_date(df.index)
    grp = df.groupby(dates)
    daily_high = grp["high"].cummax()
    daily_low = grp["low"].cummin()
    return dates, daily_high, daily_low


def indicators(df, cierre_debil_umbral, rango_mult, rango_n):
    dates = _session_date(df.index)
    _, daily_high, daily_low = _daily_ohlc(df)

    is_last_of_day = dates != dates.shift(-1)
    is_last_of_day = is_last_of_day.fillna(True)
    is_last_of_day.iloc[-1] = True

    day_range = daily_high - daily_low
    close_pos = (df["close"] - daily_low) / day_range.replace(0, np.nan)

    day_range_at_close = day_range.where(is_last_of_day)
    day_range_completed = day_range_at_close.ffill().shift(1)

    median_prev_range = day_range_completed.rolling(
        window=rango_n, min_periods=rango_n
    ).median()

    rango_ratio = day_range / median_prev_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["is_last_of_day"] = is_last_of_day
    out["daily_high"] = daily_high
    out["daily_low"] = daily_low
    out["day_range"] = day_range
    out["close_pos"] = close_pos
    out["median_prev_range"] = median_prev_range
    out["rango_ratio"] = rango_ratio
    out["cierre_debil_umbral"] = cierre_debil_umbral
    out["umbral_rango"] = rango_mult
    return out


def generate_signals(df, cierre_debil_umbral, rango_mult, rango_n):
    ind = indicators(df, cierre_debil_umbral, rango_mult, rango_n)

    is_last_of_day = ind["is_last_of_day"]
    close_pos = ind["close_pos"]
    rango_ratio = ind["rango_ratio"]

    cond_weak_close = close_pos < cierre_debil_umbral
    cond_range_ok = rango_ratio <= rango_mult

    entries = (
        is_last_of_day
        & cond_weak_close.fillna(False)
        & cond_range_ok.fillna(False)
    )

    dates = _session_date(df.index)
    is_first_of_day = dates != dates.shift(1)
    is_first_of_day = is_first_of_day.fillna(True)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    first_of_day_positions = np.flatnonzero(is_first_of_day.to_numpy())

    for pos in entry_positions:
        later_firsts = first_of_day_positions[first_of_day_positions > pos]
        if len(later_firsts) > 0:
            exits.iloc[later_firsts[0]] = True
        elif pos + 1 < len(df):
            exits.iloc[pos + 1] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits