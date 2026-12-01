import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "hora_entrada": (2, 10, "int"),
    "hora_salida": (11, 20, "int"),
}


def indicators(df, ma_n, hora_entrada, hora_salida):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    weekday = pd.Series(df.index.weekday, index=df.index).astype(float)

    is_entry_hour = (hour == float(hora_entrada)).astype(float)
    is_salida_or_later = (hour >= float(hora_salida)).astype(float)
    is_business_day = (weekday < 5).astype(float)
    trend_up = (close > ma).astype(float)

    out = pd.DataFrame(
        {
            "ma": ma.astype(float),
            "hour": hour,
            "weekday": weekday,
            "is_entry_hour": is_entry_hour,
            "is_salida_or_later": is_salida_or_later,
            "is_business_day": is_business_day,
            "trend_up": trend_up,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, hora_entrada, hora_salida):
    n = len(df)
    ind = indicators(df, ma_n, hora_entrada, hora_salida)

    hour = df.index.hour.to_numpy()
    weekday = df.index.weekday.to_numpy()
    is_business_day = weekday < 5

    ma = ind["ma"].to_numpy()
    close = df["close"].to_numpy()
    trend_up = close > ma

    entry_mask = (hour == hora_entrada) & is_business_day & trend_up

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.iloc[:] = entry_mask

    if n == 0:
        return entries, exits

    positions = np.arange(n)
    day_codes = pd.factorize(df.index.date)[0]

    exit_mask = np.zeros(n, dtype=bool)

    unique_days = np.unique(day_codes)
    for d in unique_days:
        idx_in_day = positions[day_codes == d]
        if not entry_mask[idx_in_day].any():
            continue

        hours_in_day = hour[idx_in_day]
        candidates = idx_in_day[hours_in_day >= hora_salida]

        if candidates.size > 0:
            exit_pos = candidates[0]
        else:
            last_pos_of_day = idx_in_day[-1]
            after_day = positions[positions > last_pos_of_day]
            if after_day.size > 0:
                exit_pos = after_day[0]
            else:
                exit_pos = None

        if exit_pos is not None:
            exit_mask[exit_pos] = True

    exits.iloc[:] = exit_mask

    return entries, exits