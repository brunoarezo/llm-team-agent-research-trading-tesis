import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # dia de la semana de entrada: 0=lunes ... 4=viernes
    "dia_salida": (0, 4, "int"),       # dia de la semana en que se fuerza la salida (cierre de esa jornada)
    "hold_bars": (1, 30, "int"),       # barras 4h maximas en la posicion (hasta ~5 dias de trading)
    "umbral_ret": (-0.03, 0.03, "float"),  # umbral sobre el retorno de la semana previa ya cerrada
}


def _week_keys(idx):
    iso = idx.isocalendar()
    return pd.Series(list(zip(iso["year"].to_numpy(), iso["week"].to_numpy())), index=idx)


def indicators(df, dia_entrada, dia_salida, hold_bars, umbral_ret):
    idx = df.index

    dow = pd.Series(idx.dayofweek, index=idx)

    # primera barra de cada dia natural: se compara solo contra la barra anterior (pasado)
    day_dates = pd.Series(idx.normalize(), index=idx)
    is_first_bar_of_day = day_dates != day_dates.shift(1)
    is_first_bar_of_day.iloc[0] = True

    # ultima barra de cada dia natural: se detecta por la hora del propio bar (rejilla fija 4h),
    # no por informacion de barras futuras
    hour = pd.Series(idx.hour, index=idx)
    last_hour = int(hour.max())
    is_last_bar_of_day = hour == last_hour

    # retorno semanal (open->close) por semana ISO, usando solo semanas ya cerradas
    week_key = _week_keys(idx)
    tmp = pd.DataFrame({"week_key": week_key, "open": df["open"], "close": df["close"]}, index=idx)
    weekly_open = tmp.groupby("week_key")["open"].first().sort_index()
    weekly_close = tmp.groupby("week_key")["close"].last().sort_index()
    weekly_ret = weekly_close / weekly_open - 1.0
    weekly_ret_prev_closed = weekly_ret.shift(1)  # retorno de la semana anterior a cada semana

    prev_week_ret = week_key.map(weekly_ret_prev_closed)
    prev_week_ret = pd.Series(prev_week_ret.to_numpy(), index=idx)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow.astype(float)
    out["prev_week_ret"] = prev_week_ret.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    return out


def generate_signals(df, dia_entrada, dia_salida, hold_bars, umbral_ret):
    ind = indicators(df, dia_entrada, dia_salida, hold_bars, umbral_ret)

    n = len(df)
    dow = ind["dow"].to_numpy()
    prev_week_ret = ind["prev_week_ret"].to_numpy()
    is_first_bar_of_day = ind["is_first_bar_of_day"].to_numpy().astype(bool)
    is_last_bar_of_day = ind["is_last_bar_of_day"].to_numpy().astype(bool)

    raw_entry = (
        (dow == dia_entrada)
        & is_first_bar_of_day
        & (prev_week_ret < umbral_ret)
    )

    # arrays propios y escribibles (evita el error de "assignment destination is read-only"
    # que aparece al mutar in-place un array derivado de .values de un DataFrame/Series)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            day_exit = bool(is_last_bar_of_day[i]) and (dow[i] == dia_salida)
            if bars_held >= hold_bars or day_exit:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits