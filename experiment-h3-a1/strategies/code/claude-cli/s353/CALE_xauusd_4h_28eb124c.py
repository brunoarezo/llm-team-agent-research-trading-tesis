import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 20, "int"),
    "exit_hour": (0, 20, "int"),
    "ma_len": (5, 60, "int"),
    "stop_k": (1.0, 5.0, "float"),
    "vol_len": (5, 60, "int"),
}


def indicators(df, entry_hour, exit_hour, ma_len, stop_k, vol_len):
    close = df["close"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    ret = close.pct_change()
    vol = ret.rolling(window=vol_len, min_periods=vol_len).std()

    dow = df.index.dayofweek  # Monday=0 ... Sunday=6
    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol"] = vol
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, entry_hour, exit_hour, ma_len, stop_k, vol_len):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_hour, exit_hour, ma_len, stop_k, vol_len)
    ma = ind["ma"]
    vol = ind["vol"]
    dow = ind["dow"]
    hour = ind["hour"]
    ret = close.pct_change()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_wednesday = dow == 2
    is_friday = dow == 4

    # Último cierre del martes por encima de la media móvil (estructura),
    # usando solo información disponible hasta esa barra (shift(1) para no
    # mirar la barra actual al evaluar la condición de entrada).
    tuesday_close_above_ma = (close > ma)

    entry_candidate = (
        is_wednesday
        & (hour >= entry_hour)
        & tuesday_close_above_ma.shift(1).fillna(False)
    )

    # Para marcar solo la PRIMERA barra de miércoles que cumple la condición,
    # usamos el hecho de que la barra anterior no era ya una entrada válida
    # dentro del mismo miércoles (es decir, no era miércoles con hour>=entry_hour).
    prev_was_wednesday_entry_window = (
        is_wednesday.shift(1).fillna(False) & (hour.shift(1).fillna(-1) >= entry_hour)
    )
    first_entry_bar = entry_candidate & (~prev_was_wednesday_entry_window)

    entries = first_entry_bar

    # Salida: primera barra del viernes con hour >= exit_hour
    exit_candidate = is_friday & (hour >= exit_hour)
    prev_was_friday_exit_window = (
        is_friday.shift(1).fillna(False) & (hour.shift(1).fillna(-1) >= exit_hour)
    )
    first_exit_bar = exit_candidate & (~prev_was_friday_exit_window)

    exits = first_exit_bar.copy()

    # Si no existe barra de viernes con hour>=exit_hour en la semana, salir en
    # la última barra disponible de esa semana (recorremos barra a barra,
    # solo con información pasada/presente, sin mirar al futuro).
    iso_year = pd.Index(df.index).isocalendar().year.values
    iso_week = pd.Index(df.index).isocalendar().week.values
    week_id = iso_year * 100 + iso_week

    in_position = False
    entry_week = None
    week_has_exit_fired = {}

    close_arr = close.values
    ret_arr = ret.values
    vol_arr = vol.values
    entries_arr = entries.values.copy()
    exits_arr = exits.values.copy()

    entry_price = np.nan
    cum_loss = 0.0

    for i in range(n):
        wk = week_id[i]

        if in_position:
            # Acumular pérdida desde la entrada (en términos de retorno simple)
            if i > 0 and not np.isnan(ret_arr[i]):
                cum_loss = (close_arr[i] / entry_price) - 1.0
            else:
                cum_loss = 0.0

            v = vol_arr[i]
            stop_triggered = (
                not np.isnan(v) and v > 0 and cum_loss < -(stop_k * v)
            )

            is_last_bar_of_week = (i == n - 1) or (week_id[i + 1] != wk)

            if exits_arr[i]:
                in_position = False
                entry_price = np.nan
            elif stop_triggered:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
            elif is_last_bar_of_week and entry_week == wk:
                # No hubo barra de salida válida en la semana de entrada:
                # forzar salida en la última barra disponible de esa semana.
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_week = wk
            cum_loss = 0.0

    entries_final = pd.Series(entries_arr, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    return entries_final, exits_final