import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.0, 3.0, "float"),
    "vol_n": (10, 40, "int"),
    "hold_max": (4, 20, "int"),
    "session_start": (6, 10, "int"),
    "session_end": (15, 19, "int"),
}


def indicators(df, vol_mult, vol_n, hold_max, session_start, session_end):
    idx = df.index

    day = pd.Series(idx.date, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    high = df["high"]
    volume = df["volume"]

    # Máximo del día natural anterior (calculado con datos ya cerrados,
    # sin usar la sesión actual): agrupamos por día el máximo intradía y
    # lo desplazamos 1 día calendario mediante mapeo por fecha previa.
    daily_high = high.groupby(day).max()
    daily_high_by_day = daily_high.reindex(day.values)
    daily_high_by_day.index = idx

    unique_days = pd.Series(sorted(daily_high.index))
    prev_day_map = pd.Series(unique_days.values, index=unique_days.values).shift(1)
    prev_day_of = day.map(prev_day_map)

    prev_day_high = prev_day_of.map(daily_high)
    prev_day_high = pd.Series(prev_day_high.values, index=idx)

    # Media móvil de volumen de tics de las vol_n barras previas (sin
    # incluir la barra actual).
    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=idx)
    out["prev_day_high"] = prev_day_high
    out["vol_ratio"] = vol_ratio
    out["hour"] = hour.astype(float)
    out["day_id"] = pd.factorize(day.values)[0]
    return out


def generate_signals(df, vol_mult, vol_n, hold_max, session_start, session_end):
    ind = indicators(df, vol_mult, vol_n, hold_max, session_start, session_end)

    close = df["close"]
    prev_day_high = ind["prev_day_high"]
    vol_ratio = ind["vol_ratio"]
    hour = ind["hour"]
    day_id = ind["day_id"]

    in_session = (hour >= session_start) & (hour < session_end)
    breakout = close > prev_day_high
    vol_confirm = vol_ratio > vol_mult
    valid_ref = prev_day_high.notna() & vol_ratio.notna()

    raw_signal = breakout & vol_confirm & in_session & valid_ref

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    day_arr = day_id.values
    hour_arr = hour.values
    close_arr = close.values
    ph_arr = prev_day_high.values
    raw_arr = raw_signal.values

    in_position = False
    entry_bar = -1
    entry_day = -1
    already_fired_today = False
    last_day = -1

    for i in range(n):
        if day_arr[i] != last_day:
            already_fired_today = False
            last_day = day_arr[i]

        if in_position:
            invalidated = close_arr[i] < ph_arr[entry_bar] if entry_bar >= 0 else False
            bars_held = i - entry_bar
            end_of_day_close = (day_arr[i] == entry_day) and (hour_arr[i] >= 21)
            new_day = day_arr[i] != entry_day

            if invalidated or bars_held >= hold_max or end_of_day_close or new_day:
                exits[i] = True
                in_position = False
                entry_bar = -1
                entry_day = -1
                continue

        if (not in_position) and (not already_fired_today) and raw_arr[i]:
            entries[i] = True
            in_position = True
            entry_bar = i
            entry_day = day_arr[i]
            already_fired_today = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s