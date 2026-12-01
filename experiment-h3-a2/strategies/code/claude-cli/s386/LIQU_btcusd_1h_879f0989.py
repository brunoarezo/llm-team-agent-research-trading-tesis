import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "hora_salida": (0, 20, "int"),
    "umbral_caida": (0.005, 0.05, "float"),
    "hold_bars": (12, 48, "int"),
}


def _friday_close_series(df):
    # Serie del último close conocido del viernes, propagada hacia adelante,
    # solo usando información ya disponible en la barra actual (sin mirar al futuro).
    dow = df.index.dayofweek
    is_friday = dow == 4
    friday_close = pd.Series(np.where(is_friday, df["close"].to_numpy(), np.nan), index=df.index)
    friday_close = friday_close.ffill()
    return friday_close


def indicators(df, hora_entrada, hora_salida, umbral_caida, hold_bars):
    friday_close = _friday_close_series(df)
    weekend_return = df["close"] / friday_close - 1.0

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["friday_close"] = friday_close
    out["weekend_return"] = weekend_return
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_caida, hold_bars):
    ind = indicators(df, hora_entrada, hora_salida, umbral_caida, hold_bars)

    dow = ind["dow"].to_numpy()
    hour = ind["hour"].to_numpy()
    weekend_return = ind["weekend_return"].to_numpy()

    is_sunday = dow == 6
    is_entry_hour = hour == hora_entrada
    is_crash = weekend_return < -umbral_caida
    valid = ~np.isnan(weekend_return)

    entry_mask = is_sunday & is_entry_hour & is_crash & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_indices = np.flatnonzero(entry_mask)

    in_position = False
    entry_pos = -1

    for i in range(n):
        if not in_position:
            if entry_mask[i]:
                entries[i] = True
                in_position = True
                entry_pos = i
        else:
            bars_held = i - entry_pos
            is_monday_exit_hour = (dow[i] == 0) and (hour[i] == hora_salida)
            timed_out = bars_held >= hold_bars
            if is_monday_exit_hour or timed_out:
                exits[i] = True
                in_position = False
                entry_pos = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits