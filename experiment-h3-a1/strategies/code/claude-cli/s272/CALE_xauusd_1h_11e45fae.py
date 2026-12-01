import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow": (0, 4, "int"),
    "entry_hour": (0, 23, "int"),
    "ma_len": (10, 100, "int"),
    "hold_bars": (6, 72, "int"),
}


def indicators(df, dow, entry_hour, ma_len, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    idx = df.index
    day_of_week = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_target_dow = (day_of_week == dow)
    is_new_day = day_of_week != day_of_week.shift(1)
    hour_ok = hour >= entry_hour

    trend_ok = close > ma

    out = pd.DataFrame(index=idx)
    out["ma"] = ma
    out["day_of_week"] = day_of_week
    out["hour"] = hour
    out["is_target_dow"] = is_target_dow.astype(int)
    out["is_new_day"] = is_new_day.astype(int)
    out["hour_ok"] = hour_ok.astype(int)
    out["trend_ok"] = trend_ok.astype(int)
    return out


def generate_signals(df, dow, entry_hour, ma_len, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    idx = df.index
    day_of_week = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_target_dow = (day_of_week == dow)
    is_new_day = day_of_week != day_of_week.shift(1)
    hour_ok = hour >= entry_hour

    # Primera barra cerrada del día objetivo cuya hora de inicio sea >= entry_hour:
    # marcamos el primer bloque contiguo (mismo día, hour_ok True) desde que empieza.
    hour_ok_start = hour_ok & (~hour_ok.shift(1).fillna(False))
    entry_candidate = is_target_dow & hour_ok & (is_new_day | hour_ok_start)

    # Nos aseguramos de tomar solo la PRIMERA barra válida del día objetivo,
    # no todas las que cumplen hour_ok >= entry_hour durante ese día.
    day_id = (day_of_week != day_of_week.shift(1)).cumsum()
    candidate_mask = is_target_dow & hour_ok
    first_in_day = candidate_mask & (~candidate_mask.groupby(day_id).cumsum().shift(1).fillna(0).astype(bool))
    # Recalcular correctamente: primera barra True dentro de cada bloque de día consecutivo
    grp_cumsum = candidate_mask.groupby(day_id).cumsum()
    first_in_day = candidate_mask & (grp_cumsum == 1)

    # Filtro de tendencia usando la media móvil de la barra previa al día objetivo
    trend_ok = (close.shift(1) > ma.shift(1))

    entries = first_in_day & trend_ok
    entries = entries.fillna(False)

    # Salida fija: hold_bars barras después de la entrada
    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=idx)

    return entries, exits