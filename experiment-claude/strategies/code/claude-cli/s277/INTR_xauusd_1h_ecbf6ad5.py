import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (1, 3, "int"),       # 0=lunes ... 4=viernes; por defecto miércoles=2, rango martes-jueves
    "hora_entrada": (0, 23, "int"),    # hora de la barra de entrada
    "hold_bars": (1, 48, "int"),       # barras en posición tras la entrada
}


def indicators(df, dia_semana, hora_entrada, hold_bars):
    dow = df.index.dayofweek
    dates = df.index.normalize()

    # Rango (high-low) y punto medio de cada día, calculado solo con barras
    # ya cerradas hasta el momento (expandiendo dentro del día).
    day_high_run = df.groupby(dates)["high"].cummax()
    day_low_run = df.groupby(dates)["low"].cummin()
    day_mid_run = (day_high_run + day_low_run) / 2.0

    # Cierre final de cada día: se obtiene con el último valor conocido del
    # día ANTERIOR ya completo. Se calcula tomando el último close y el
    # último mid de cada fecha, y luego desplazando por día (no por barra),
    # de modo que en cualquier barra del día actual solo se ve el día previo
    # completo, nunca información futura dentro del día en curso.
    daily_close = df.groupby(dates)["close"].last()
    daily_high = df.groupby(dates)["high"].max()
    daily_low = df.groupby(dates)["low"].min()
    daily_mid = (daily_high + daily_low) / 2.0

    prev_daily_close = daily_close.shift(1)
    prev_daily_mid = daily_mid.shift(1)

    prev_close_mapped = dates.map(prev_daily_close)
    prev_mid_mapped = dates.map(prev_daily_mid)

    prev_close_below_mid = (prev_close_mapped < prev_mid_mapped).astype(float)

    out = pd.DataFrame(index=df.index)
    out["day_mid_running"] = day_mid_run
    out["prev_day_close"] = prev_close_mapped
    out["prev_day_mid"] = prev_mid_mapped
    out["prev_close_below_mid"] = prev_close_below_mid
    out["dow"] = dow
    out["hour"] = df.index.hour
    return out


def generate_signals(df, dia_semana, hora_entrada, hold_bars):
    ind = indicators(df, dia_semana, hora_entrada, hold_bars)

    is_target_day = ind["dow"] == dia_semana
    is_entry_hour = ind["hour"] == hora_entrada
    prev_below = ind["prev_close_below_mid"] == 1.0
    prev_data_valid = ind["prev_day_close"].notna() & ind["prev_day_mid"].notna()

    entries = (is_target_day & is_entry_hour & prev_below & prev_data_valid).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(n, dtype=bool)
    for idx in entry_idx:
        exit_idx = idx + hold_bars
        if exit_idx < n:
            exits_arr[exit_idx] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits