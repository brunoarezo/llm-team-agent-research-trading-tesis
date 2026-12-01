import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 5, "int"),
    "hora_salida": (6, 11, "int"),
    "ret_min": (0.0001, 0.01, "float"),
    "max_hold": (2, 10, "int"),
}

def _us_session_return(df):
    # Retorno de la sesión americana previa YA CERRADA (13:00-21:00 UTC aprox),
    # calculado con barras cerradas, se asigna al día siguiente.
    hours = df.index.hour
    us_mask = (hours >= 13) & (hours <= 21)

    dates = df.index.normalize()
    us_first_close = pd.Series(np.where(us_mask, df["close"], np.nan), index=df.index)
    grp = pd.Series(dates, index=df.index)

    first_close_by_day = us_first_close.groupby(grp).transform("first")
    last_close_by_day = us_first_close.groupby(grp).transform("last")

    us_ret_by_day = (last_close_by_day / first_close_by_day) - 1.0

    daily_ret = us_ret_by_day.groupby(grp).last()
    daily_ret.index = pd.to_datetime(daily_ret.index)

    prev_day_ret = daily_ret.shift(1)

    result = grp.map(prev_day_ret)
    result.index = df.index
    return result


def indicators(df, hora_entrada, hora_salida, ret_min, max_hold):
    us_prev_ret = _us_session_return(df)

    out = pd.DataFrame(index=df.index)
    out["us_prev_session_ret"] = us_prev_ret
    out["hour"] = df.index.hour
    out["is_entry_hour"] = (df.index.hour == hora_entrada).astype(int)
    out["is_exit_hour"] = (df.index.hour == hora_salida).astype(int)
    return out


def generate_signals(df, hora_entrada, hora_salida, ret_min, max_hold):
    ind = indicators(df, hora_entrada, hora_salida, ret_min, max_hold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_entry_hour = ind["is_entry_hour"].values.astype(bool)
    is_exit_hour = ind["is_exit_hour"].values.astype(bool)
    us_ret = ind["us_prev_session_ret"].values
    dates = df.index.normalize()

    entry_cond = is_entry_hour & (~np.isnan(us_ret)) & (us_ret > ret_min)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if entry_cond[i]:
            entries_arr[i] = True
            entry_day = dates[i]
            exit_idx = None
            j = i + 1
            steps = 0
            while j < n and steps < max_hold:
                if dates[j] != entry_day:
                    exit_idx = j
                    break
                if is_exit_hour[j]:
                    exit_idx = j
                    break
                j += 1
                steps += 1
            if exit_idx is None:
                exit_idx = min(i + max_hold, n - 1)
            exits_arr[exit_idx] = True
            i = exit_idx + 1
        else:
            i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits