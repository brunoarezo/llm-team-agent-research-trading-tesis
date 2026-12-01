import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (9, 21, "int"),
    "tercio": (0.20, 0.50, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, hora_entrada, tercio, hold_bars):
    day = df.index.normalize()

    # Apertura del día (fija desde la primera barra ya cerrada del día).
    day_open = df.groupby(day)["open"].transform("first")

    # Máximo/mínimo acumulados del día hasta la barra actual (sin mirar al futuro).
    day_high_cum = df.groupby(day)["high"].cummax()
    day_low_cum = df.groupby(day)["low"].cummin()
    day_range_cum = (day_high_cum - day_low_cum).replace(0, np.nan)

    ret_intraday = (df["close"] - day_open) / day_open
    pos_in_range = ((df["close"] - day_low_cum) / day_range_cum).fillna(1.0)

    is_tuesday = (df.index.dayofweek == 1).astype(int)
    is_entry_hour = (df.index.hour == hora_entrada).astype(int)
    tercio_level = day_low_cum + tercio * (day_high_cum - day_low_cum)

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "day_high_cum": day_high_cum,
            "day_low_cum": day_low_cum,
            "ret_intraday": ret_intraday,
            "pos_in_range": pos_in_range,
            "tercio_level": tercio_level,
            "is_tuesday": is_tuesday.astype(float),
            "is_entry_hour": is_entry_hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, tercio, hold_bars):
    ind = indicators(df, hora_entrada, tercio, hold_bars)

    entries = (
        (ind["is_tuesday"] == 1)
        & (ind["is_entry_hour"] == 1)
        & (ind["ret_intraday"] < 0)
        & (df["close"] <= ind["tercio_level"])
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high_vals = df["high"].values
    threshold_vals = ind["day_high_cum"].values
    entry_positions = np.flatnonzero(entries.values)

    for idx in entry_positions:
        threshold = threshold_vals[idx]
        limit = min(idx + hold_bars, n - 1)
        exit_idx = limit
        for j in range(idx + 1, limit + 1):
            if high_vals[j] > threshold:
                exit_idx = j
                break
        exits.iloc[exit_idx] = True

    return entries, exits