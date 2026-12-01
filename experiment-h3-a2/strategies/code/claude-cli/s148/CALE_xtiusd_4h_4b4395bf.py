import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),     # hora del lunes a partir de la cual se permite la entrada
    "exit_hour": (0, 23, "int"),      # hora del miércoles a partir de la cual se fuerza la salida por tiempo
    "ret_max": (0.01, 0.15, "float"), # máxima magnitud (abs) del retorno de la semana previa para permitir entrar
    "stop_pct": (0.02, 0.20, "float"),# stop de pérdidas desde el precio de entrada
}


def _week_period(index):
    # Semana calendario (lunes-domingo) a la que pertenece cada barra.
    return index.to_period("W-SUN")


def _prev_week_return_series(df):
    """
    Devuelve, para cada barra, el retorno de la SEMANA ANTERIOR a la semana
    en curso, definido como (cierre viernes de esa semana anterior /
    cierre viernes de la semana previa a esa) - 1.
    Solo usa cierres de viernes ya ocurridos: no hay fuga de información futura.
    """
    idx = df.index
    weekday = idx.dayofweek
    week_period = _week_period(idx)

    friday_close = df["close"].where(weekday == 4)
    weekly_friday_close = friday_close.groupby(week_period).last().sort_index()

    weekly_ret = weekly_friday_close.pct_change()
    # Para la semana p, el retorno de la semana ANTERIOR (p-1) es weekly_ret
    # desplazado una posición (basado únicamente en cierres pasados).
    prev_week_ret_by_week = weekly_ret.shift(1)

    week_period_series = pd.Series(week_period, index=idx)
    prev_week_ret = week_period_series.map(prev_week_ret_by_week)
    return prev_week_ret


def indicators(df, entry_hour, exit_hour, ret_max, stop_pct):
    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx).astype(float)  # 0=lunes ... 4=viernes
    hour = pd.Series(idx.hour, index=idx).astype(float)
    prev_week_return = _prev_week_return_series(df)

    out = pd.DataFrame(
        {
            "weekday": weekday,
            "hour": hour,
            "prev_week_return": prev_week_return,
        },
        index=idx,
    )
    return out


def generate_signals(df, entry_hour, exit_hour, ret_max, stop_pct):
    ind = indicators(df, entry_hour, exit_hour, ret_max, stop_pct)

    weekday = ind["weekday"].to_numpy()
    hour = ind["hour"].to_numpy()
    prev_ret = ind["prev_week_return"].to_numpy()
    close = df["close"].to_numpy()

    week_period = _week_period(df.index)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entered_this_week = False
    last_week_seen = None

    for i in range(n):
        wp = week_period[i]
        if wp != last_week_seen:
            entered_this_week = False
            last_week_seen = wp

        if in_position:
            ret_since_entry = close[i] / entry_price - 1.0
            cond_time_exit = (weekday[i] == 2) and (hour[i] >= exit_hour)  # miércoles
            cond_stop = ret_since_entry <= -stop_pct
            if cond_time_exit or cond_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan
        else:
            if not entered_this_week:
                cond_time_entry = (weekday[i] == 0) and (hour[i] >= entry_hour)  # lunes
                if cond_time_entry:
                    pr = prev_ret[i]
                    # Filtro real de entrada: si la magnitud del retorno de la
                    # semana previa supera ret_max, esta semana NO se entra.
                    cond_ret_ok = np.isnan(pr) or (abs(pr) <= ret_max)
                    if cond_ret_ok:
                        entries[i] = True
                        in_position = True
                        entry_price = close[i]
                        entered_this_week = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s