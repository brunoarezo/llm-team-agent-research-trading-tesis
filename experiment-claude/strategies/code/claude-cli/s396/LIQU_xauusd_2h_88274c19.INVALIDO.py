import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 23, "int"),
    "atr_len": (10, 90, "int"),
    "ratio_rango_max": (0.5, 5.0, "float"),
    "hora_salida": (0, 8, "int"),
    "hold_max": (1, 12, "int"),
}


def indicators(df, hora_cierre, atr_len, ratio_rango_max, hora_salida, hold_max):
    idx = df.index
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    iso = idx.isocalendar()
    week_key = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=idx,
    )

    week_high = high.groupby(week_key).cummax()
    week_low = low.groupby(week_key).cummin()
    week_range = week_high - week_low
    range_ratio = week_range / atr

    close_hour = pd.Series((idx.hour + 2) % 24, index=idx)

    out = pd.DataFrame(
        {
            "atr": atr,
            "week_range": week_range,
            "range_ratio": range_ratio,
            "close_hour": close_hour,
            "week_key": week_key,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_cierre, atr_len, ratio_rango_max, hora_salida, hold_max):
    ind = indicators(df, hora_cierre, atr_len, ratio_rango_max, hora_salida, hold_max)
    idx = df.index
    n = len(idx)

    is_friday = idx.weekday == 4
    target_close_hour = (hora_cierre // 2) * 2

    cond_entry = (
        is_friday
        & (ind["close_hour"].values == target_close_hour)
        & (ind["range_ratio"].values < ratio_rango_max)
        & ind["atr"].notna().values
        & ind["range_ratio"].notna().values
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    hour_arr = idx.hour
    week_key_arr = ind["week_key"].values
    entry_positions = np.flatnonzero(cond_entry)

    for pos in entry_positions:
        entries.iloc[pos] = True
        entry_week = week_key_arr[pos]
        max_pos = min(n - 1, pos + hold_max)
        exit_pos = max_pos

        for j in range(pos + 1, max_pos + 1):
            if week_key_arr[j] != entry_week and hour_arr[j] >= hora_salida:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits