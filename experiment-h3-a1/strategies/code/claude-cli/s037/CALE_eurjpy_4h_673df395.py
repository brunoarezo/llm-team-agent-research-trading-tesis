import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_ent": (0, 4, "int"),
    "hora_ent": (0, 23, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, dia_ent, hora_ent, hold_bars):
    close = df["close"]

    # Periodo semanal (semana termina en domingo) al que pertenece cada barra
    week_period = df.index.to_period("W-SUN")

    # Cierre semanal: último precio disponible dentro de cada semana
    weekly_close = close.resample("W-SUN").last()
    weekly_close.index = weekly_close.index.to_period("W-SUN")

    # Cierre de la semana anterior completa y de la semana previa a esa,
    # vistos desde la semana "actual" (shift trabaja sobre periodos, no
    # sobre las barras intradía, por lo que nunca usa la propia semana en curso)
    prev_week_close = weekly_close.shift(1)
    prev_prev_week_close = weekly_close.shift(2)

    mapped_prev = prev_week_close.reindex(week_period).to_numpy()
    mapped_prev_prev = prev_prev_week_close.reindex(week_period).to_numpy()

    weekly_direction_diff = mapped_prev - mapped_prev_prev

    # Redondea la hora deseada al múltiplo de 4 más cercano (barras de 4h)
    hora_valida = int(round(hora_ent / 4.0)) * 4 % 24

    entry_day_flag = (df.index.dayofweek == dia_ent).astype(int)
    entry_hour_flag = (df.index.hour == hora_valida).astype(int)

    out = pd.DataFrame(
        {
            "weekly_prev_close": mapped_prev,
            "weekly_prev_prev_close": mapped_prev_prev,
            "weekly_direction_diff": weekly_direction_diff,
            "entry_day_flag": entry_day_flag,
            "entry_hour_flag": entry_hour_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_ent, hora_ent, hold_bars):
    ind = indicators(df, dia_ent, hora_ent, hold_bars)

    direction_ok = (ind["weekly_direction_diff"] > 0).to_numpy()
    day_ok = (ind["entry_day_flag"] == 1).to_numpy()
    hour_ok = (ind["entry_hour_flag"] == 1).to_numpy()

    entries_arr = day_ok & hour_ok & direction_ok
    entries = pd.Series(entries_arr, index=df.index).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    dates = df.index.date

    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        entry_date = dates[pos]
        # última barra que comparte el mismo día calendario que la entrada
        same_day_mask = dates[pos:] == entry_date
        last_offset = np.max(np.flatnonzero(same_day_mask))
        last_pos_of_day = pos + last_offset

        exit_pos = min(pos + hold_bars, last_pos_of_day)
        exit_pos = min(exit_pos, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits