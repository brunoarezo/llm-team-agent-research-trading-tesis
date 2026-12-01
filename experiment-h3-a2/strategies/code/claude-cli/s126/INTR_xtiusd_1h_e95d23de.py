import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (12, 22, "int"),
    "trend_floor": (0.005, 0.06, "float"),
    "range_cap": (1.0, 4.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def _prev_closed_session_return(df):
    # Retorno de la sesion diaria previa YA CERRADA: close(D-1)/close(D-2) - 1,
    # difundido a todas las barras intradiarias del dia D. Solo usa cierres
    # de dias anteriores, nunca datos del dia en curso.
    daily_close = df["close"].resample("D").last()
    daily_ret = daily_close.pct_change()
    prev_ret_daily = daily_ret.shift(1)

    day_key = df.index.floor("D")
    mapped = prev_ret_daily.reindex(day_key, method="ffill")
    return pd.Series(mapped.values, index=df.index)


def indicators(df, entry_hour, trend_floor, range_cap, hold_bars):
    bar_range = df["high"] - df["low"]
    closed_range = bar_range.shift(1)
    avg_range_50 = closed_range.rolling(50).mean()

    prev_session_return = _prev_closed_session_return(df)

    out = pd.DataFrame(index=df.index)
    out["prev_session_return"] = prev_session_return
    out["prev_bar_range"] = closed_range
    out["avg_range_50"] = avg_range_50
    out["hour_of_day"] = df.index.hour.astype(float)
    return out


def generate_signals(df, entry_hour, trend_floor, range_cap, hold_bars):
    ind = indicators(df, entry_hour, trend_floor, range_cap, hold_bars)

    hour_match = ind["hour_of_day"] == float(entry_hour)
    trend_ok = ind["prev_session_return"] > -trend_floor
    range_ok = ind["prev_bar_range"] <= (range_cap * ind["avg_range_50"])

    raw_entry = (hour_match & trend_ok & range_ok).to_numpy()

    lows = df["low"].to_numpy()
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_low = np.nan

    for i in range(n):
        just_exited = False
        if in_position:
            bars_since_entry += 1
            forced_stop = lows[i] < entry_low
            time_stop = bars_since_entry >= hold_bars
            if forced_stop or time_stop:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                entry_low = np.nan
                just_exited = True

        if (not in_position) and (not just_exited) and raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            entry_low = lows[i]

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)