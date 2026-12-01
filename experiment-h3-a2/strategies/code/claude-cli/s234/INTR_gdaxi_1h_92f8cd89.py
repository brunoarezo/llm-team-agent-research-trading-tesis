import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 9, "int"),
    "hora_salida": (10, 14, "int"),
    "gap_min": (0.0005, 0.006, "float"),
    "prev_ret_min": (0.0, 0.004, "float"),
    "stop_pct": (0.003, 0.02, "float"),
}


def indicators(df, hora_entrada, hora_salida, gap_min, prev_ret_min, stop_pct):
    close = df["close"]
    open_ = df["open"]

    dates = df.index.normalize()
    is_new_day = pd.Series(dates, index=df.index).ne(pd.Series(dates, index=df.index).shift(1))
    is_new_day.iloc[0] = True

    # Cierre de la última barra completa del día anterior, disponible sin
    # mirar al futuro: se propaga hacia adelante desde el cierre de la
    # última barra vista de cada día, y se usa solo en la primera barra
    # del día siguiente.
    last_close_of_day = close.where(
        is_new_day.shift(-1).fillna(True).infer_objects(copy=False).astype(bool) &
        False,  # placeholder eliminado abajo
        np.nan
    )

    # Construcción robusta sin usar información futura:
    # last_close_seen[t] = close de la barra anterior a t si t es la primera
    # barra de un nuevo día (equivale al cierre de la última barra del día
    # previo), calculado únicamente con .shift(1).
    prev_close = close.shift(1)
    last_close_prev_day = prev_close.where(is_new_day, np.nan).ffill()

    # Retorno de esa última barra del día previo (fuerza del cierre americano
    # indirecto): close_prev_day_last / close anterior a esa barra - 1,
    # calculado también solo con shifts hacia el pasado y propagado.
    prev_bar_ret_raw = np.log(close.shift(1) / close.shift(2))
    prev_bar_ret = prev_bar_ret_raw.where(is_new_day, np.nan).ffill()

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)
    is_exit_hour = pd.Series(hour == hora_salida, index=df.index)

    # Hueco de apertura en retorno log: open actual vs cierre última barra día anterior
    gap_ret = np.log(open_ / last_close_prev_day)

    out = pd.DataFrame(index=df.index)
    out["last_close_prev_day"] = last_close_prev_day
    out["prev_bar_ret"] = prev_bar_ret
    out["gap_ret"] = gap_ret
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)
    out["is_new_day"] = is_new_day.astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, gap_min, prev_ret_min, stop_pct):
    ind = indicators(df, hora_entrada, hora_salida, gap_min, prev_ret_min, stop_pct)

    close = df["close"]
    dates = close.index.normalize()
    date_series = pd.Series(dates, index=df.index)

    entry_cond = (
        (ind["is_entry_hour"] > 0.5)
        & (ind["gap_ret"] < -gap_min)
        & (ind["prev_bar_ret"] > prev_ret_min)
        & ind["gap_ret"].notna()
        & ind["prev_bar_ret"].notna()
    )

    entries = entry_cond.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_date = None

    values = close.values
    dates_arr = date_series.values
    is_exit_hour_arr = ind["is_exit_hour"].values
    entries_arr = entries.values

    last_idx_of_day = {}
    for i in range(n):
        d = dates_arr[i]
        last_idx_of_day[d] = i

    for i in range(n):
        d = dates_arr[i]

        if in_position:
            # stop anticipado por retorno flotante
            floating_ret = (values[i] / entry_price) - 1.0
            is_last_bar_of_day = (last_idx_of_day.get(entry_date) == i) or (d != entry_date)

            hit_exit_hour = bool(is_exit_hour_arr[i]) and d == entry_date
            hit_stop = floating_ret < -stop_pct
            hit_day_end = (d != entry_date)

            if hit_stop or hit_exit_hour or hit_day_end:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_date = None

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = values[i]
            entry_date = d

    return entries, exits