import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_threshold": (0.005, 0.05, "float"),
    "entry_hour": (0, 22, "int"),
    "hold_bars": (3, 20, "int"),
    "weekday_entry": (0, 3, "int"),
}


def _friday_close(df):
    # Última barra cerrada antes del sábado UTC: viernes (weekday=4) propagado hacia adelante
    idx = df.index
    is_friday = (idx.weekday == 4)
    friday_close_raw = df["close"].where(is_friday)
    friday_close = friday_close_raw.ffill()
    return friday_close


def _sunday_close(df):
    # Última barra cerrada antes del lunes UTC: domingo (weekday=6) propagado hacia adelante
    idx = df.index
    is_sunday = (idx.weekday == 6)
    sunday_close_raw = df["close"].where(is_sunday)
    sunday_close = sunday_close_raw.ffill()
    return sunday_close


def indicators(df, gap_threshold, entry_hour, hold_bars, weekday_entry):
    friday_close = _friday_close(df)
    sunday_close = _sunday_close(df)

    # Estos valores solo quedan "completos" para la semana en curso una vez
    # pasado el domingo; antes de eso arrastran el valor de la semana anterior
    # (ffill), lo cual es información ya conocida en ese momento, no futura.
    gap_pct = (sunday_close - friday_close) / friday_close

    out = pd.DataFrame(index=df.index)
    out["friday_close"] = friday_close
    out["sunday_close"] = sunday_close
    out["gap_pct"] = gap_pct
    out["hour"] = df.index.hour
    out["weekday"] = df.index.weekday
    return out


def generate_signals(df, gap_threshold, entry_hour, hold_bars, weekday_entry):
    ind = indicators(df, gap_threshold, entry_hour, hold_bars, weekday_entry)

    friday_close = ind["friday_close"]
    gap_pct = ind["gap_pct"]
    hour = ind["hour"]
    weekday = ind["weekday"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    gap_condition = gap_pct < -gap_threshold
    hour_condition = hour >= entry_hour
    weekday_condition = weekday == weekday_entry

    entry_mask = gap_condition & hour_condition & weekday_condition

    close = df["close"].values
    friday_close_vals = friday_close.values
    entry_mask_vals = entry_mask.values

    in_position = False
    bars_in_position = 0
    entry_friday_ref = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_mask_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
                entry_friday_ref = friday_close_vals[i]
        else:
            bars_in_position += 1
            recovered = close[i] >= entry_friday_ref
            timed_out = bars_in_position >= hold_bars
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                entry_friday_ref = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits