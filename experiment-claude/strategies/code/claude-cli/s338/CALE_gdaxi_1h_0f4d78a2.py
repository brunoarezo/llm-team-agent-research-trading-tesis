import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_max": (-0.02, 0.02, "float"),
    "dia_salida": (1, 2, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "n_atr": (5, 30, "int"),
}


def indicators(df, ret_max, dia_salida, tp_atr, n_atr):
    dow = df.index.dayofweek

    close = df["close"]
    open_ = df["open"]

    is_monday = pd.Series(dow == 0, index=df.index)

    # Retorno intradía acumulado del lunes hasta la barra actual, respecto
    # a la primera apertura del lunes (solo información pasada/presente).
    monday_group = is_monday.cumsum().where(is_monday)
    monday_open = open_.where(is_monday).groupby(monday_group).transform("first")
    monday_ret = (close - monday_open) / monday_open
    monday_ret = monday_ret.where(is_monday)

    # ATR simple (rango verdadero) sobre n_atr barras, causal.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["monday_ret"] = monday_ret
    out["is_monday"] = is_monday
    out["dow"] = dow
    out["atr"] = atr
    return out


def generate_signals(df, ret_max, dia_salida, tp_atr, n_atr):
    ind = indicators(df, ret_max, dia_salida, tp_atr, n_atr)

    dow = ind["dow"]
    is_monday = ind["is_monday"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Última barra de cada lunes: siguiente barra es un día distinto o fin de datos.
    next_dow = dow.shift(-1)
    is_last_bar_of_day = (next_dow != dow) | (np.arange(n) == n - 1)
    last_monday_bar = is_monday & is_last_bar_of_day

    monday_ret = ind["monday_ret"]
    # Propagar el retorno del lunes hasta la última barra observada de ese lunes
    # (ya es causal, no usa datos futuros: monday_ret en la última barra del
    # lunes es el retorno completo del día).
    entry_condition = last_monday_bar & (monday_ret < ret_max)

    entries = entry_condition.copy()

    entry_price = pd.Series(np.nan, index=df.index)
    entry_price[entries] = df["close"][entries]
    entry_price = entry_price.ffill().where(entries.cumsum() > 0)

    in_position = pd.Series(False, index=df.index)
    pos = False
    active_entry_price = np.nan
    active_atr = np.nan
    entries_arr = entries.values
    close_arr = df["close"].values
    dow_arr = dow.values
    atr_arr = atr.values
    is_last_bar_arr = is_last_bar_of_day.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not pos:
            if entries_arr[i]:
                pos = True
                active_entry_price = close_arr[i]
                active_atr = atr_arr[i]
        else:
            hit_tp = (
                not np.isnan(active_atr)
                and close_arr[i] > active_entry_price + tp_atr * active_atr
            )
            is_exit_day = dow_arr[i] == dia_salida
            hit_calendar_exit = is_exit_day and is_last_bar_arr[i]

            if hit_tp or hit_calendar_exit:
                exits_arr[i] = True
                pos = False
                active_entry_price = np.nan
                active_atr = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits