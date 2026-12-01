import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 3, "int"),
    "dia_salida": (2, 4, "int"),
    "hold_bars": (2, 30, "int"),
    "max_retorno_previo": (0.5, 3.0, "float"),
    "n_sem": (10, 80, "int"),
}


def indicators(df, dia_entrada, dia_salida, hold_bars, max_retorno_previo, n_sem):
    close = df["close"]

    # Retorno semanal (viernes a viernes) y su desviación típica histórica,
    # usando solo semanas YA CERRADAS en el momento de cada barra.
    weekly_close = close.resample("W-FRI").last()
    weekly_ret = weekly_close.pct_change()
    min_p = max(5, n_sem // 2)
    weekly_std = weekly_ret.rolling(n_sem, min_periods=min_p).std()

    weekly_tbl = pd.DataFrame({"w_ret": weekly_ret, "w_std": weekly_std})
    weekly_tbl.index.name = "dt"
    right = weekly_tbl.reset_index()

    left = pd.DataFrame({"dt": df.index})
    # backward + sin match exacto: en la barra correspondiente al cierre del
    # viernes aún no se usa el retorno de esa misma semana, solo el anterior.
    merged = pd.merge_asof(
        left, right, on="dt", direction="backward", allow_exact_matches=False
    )
    merged.index = df.index

    weekly_ret_prev = merged["w_ret"]
    weekly_std_prev = merged["w_std"]
    ratio_retorno_previo = weekly_ret_prev.abs() / weekly_std_prev

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    dates = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = dates.ne(dates.shift(1))
    if len(is_first_bar_of_day) > 0:
        is_first_bar_of_day.iloc[0] = True
    is_first_bar_of_day = is_first_bar_of_day.astype(float)

    # Hora de la última barra del día, deducida solo de la hora de la
    # primera barra observada (metadato de calendario, no precio futuro).
    start_hour = int(df.index.hour[0]) if len(df.index) > 0 else 0
    last_hour = (start_hour + 20) % 24
    is_last_bar_of_day = pd.Series(
        (df.index.hour == last_hour).astype(float), index=df.index
    )

    out = pd.DataFrame(
        {
            "weekly_ret_prev": weekly_ret_prev,
            "weekly_std_prev": weekly_std_prev,
            "ratio_retorno_previo": ratio_retorno_previo,
            "dow": dow,
            "is_first_bar_of_day": is_first_bar_of_day,
            "is_last_bar_of_day": is_last_bar_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, dia_salida, hold_bars, max_retorno_previo, n_sem):
    ind = indicators(df, dia_entrada, dia_salida, hold_bars, max_retorno_previo, n_sem)

    dow_arr = df.index.dayofweek.values
    is_first_bar = (ind["is_first_bar_of_day"] > 0.5).values
    is_last_bar = (ind["is_last_bar_of_day"] > 0.5).values

    filter_ok = (ind["ratio_retorno_previo"] < max_retorno_previo).fillna(False).values

    entry_day_mask = dow_arr == dia_entrada
    entries_arr = entry_day_mask & is_first_bar & filter_ok

    cap_mask = (dow_arr == dia_salida) & is_last_bar

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.where(entries_arr)[0]

    for i in entry_positions:
        search_end = min(i + hold_bars, n - 1)
        if search_end <= i:
            exits_arr[min(i, n - 1)] = True
            continue
        window = cap_mask[i + 1 : search_end + 1]
        cap_rel = np.where(window)[0]
        if cap_rel.size > 0:
            exit_pos = i + 1 + cap_rel[0]
        else:
            exit_pos = search_end
        exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits