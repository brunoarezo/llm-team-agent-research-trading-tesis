import pandas as pd
import numpy as np

PARAM_SPACE = {
    "filtro_n": (10, 60, "int"),
    "dist_filtro": (0.0, 2.0, "float"),
    "hora_entrada": (0, 5, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, filtro_n, dist_filtro, hora_entrada, hold_bars):
    close = df["close"]

    sma = close.rolling(window=filtro_n, min_periods=filtro_n).mean()
    dist_pct = (close - sma) / sma * 100.0

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    unique_hours = sorted(pd.unique(df.index.hour))
    target_hour = unique_hours[hora_entrada % len(unique_hours)]
    last_hour = max(unique_hours)

    out = pd.DataFrame(
        {
            "sma_filtro": sma,
            "dist_pct": dist_pct,
            "weekday": weekday,
            "hour": hour,
            "is_entry_day": weekday.isin([1, 2, 3]).astype(int),
            "is_entry_hour": (hour == target_hour).astype(int),
            "is_friday_cutoff": ((weekday == 4) & (hour == last_hour)).astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, filtro_n, dist_filtro, hora_entrada, hold_bars):
    close = df["close"]

    sma = close.rolling(window=filtro_n, min_periods=filtro_n).mean()

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    unique_hours = sorted(pd.unique(df.index.hour))
    target_hour = unique_hours[hora_entrada % len(unique_hours)]
    last_hour = max(unique_hours)

    dias_entrada = [1, 2, 3]  # martes, miercoles, jueves

    is_entry_day = weekday.isin(dias_entrada)
    is_entry_hour = hour == target_hour
    trend_ok = close > sma * (1.0 + dist_filtro / 100.0)

    entries = (is_entry_day & is_entry_hour & trend_ok & sma.notna()).fillna(False)

    exits_timed = entries.shift(hold_bars, fill_value=False)
    friday_cutoff = (weekday == 4) & (hour == last_hour)

    exits = (exits_timed | friday_cutoff).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits