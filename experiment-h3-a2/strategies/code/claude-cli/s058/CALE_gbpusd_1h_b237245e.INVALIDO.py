import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hora_salida": (0, 23, "int"),
    "min_ret": (0.0, 3.0, "float"),
    "hold_max": (4, 48, "int"),
    "vol_lookback": (20, 120, "int"),
}


def _daily_features(df, vol_lookback):
    day_key = df.index.normalize()
    day_open = df["open"].groupby(day_key).first()
    day_close = df["close"].groupby(day_key).last()
    daily_ret = (day_close - day_open) / day_open

    # desviacion tipica de los retornos diarios de las 'vol_lookback' sesiones
    # PREVIAS al dia en curso (excluye el propio dia mediante el shift(1))
    daily_std = daily_ret.shift(1).rolling(vol_lookback, min_periods=vol_lookback).std()

    return day_key, daily_ret, daily_std


def indicators(df, hora_entrada, hora_salida, min_ret, hold_max, vol_lookback):
    day_key, daily_ret, daily_std = _daily_features(df, vol_lookback)

    # el dia en curso recibe la info del dia anterior (para el jueves, esto
    # equivale al miercoles ya cerrado); nunca se usa informacion futura
    prev_day_ret_by_date = daily_ret.shift(1)
    prev_day_std_by_date = daily_std.shift(1)

    ret_prev_day = pd.Series(prev_day_ret_by_date.reindex(day_key).values, index=df.index)
    std_prev_60 = pd.Series(prev_day_std_by_date.reindex(day_key).values, index=df.index)

    ratio = ret_prev_day.abs() / std_prev_60.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret_prev_day": ret_prev_day,
            "std_prev_60": std_prev_60,
            "abs_ret_over_std": ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, min_ret, hold_max, vol_lookback):
    ind = indicators(df, hora_entrada, hora_salida, min_ret, hold_max, vol_lookback)

    dow = df.index.dayofweek  # lunes=0 ... jueves=3
    hour = df.index.hour

    is_thursday = dow == 3
    is_entry_hour = hour == hora_entrada
    is_exit_hour = hour == hora_salida

    ret_prev_day = ind["ret_prev_day"]
    std_prev_60 = ind["std_prev_60"]

    wednesday_bearish_strong = (
        ret_prev_day.notna()
        & std_prev_60.notna()
        & (ret_prev_day < 0)
        & (ret_prev_day.abs() > (min_ret * std_prev_60))
    )

    raw_entries = (is_thursday & is_entry_hour & wednesday_bearish_strong).to_numpy()
    exit_hour_flag = (is_thursday & is_exit_hour).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_trade = False
    bars_in_trade = 0

    for i in range(n):
        if not in_trade and raw_entries[i]:
            entries_arr[i] = True
            in_trade = True
            bars_in_trade = 0
            continue

        if in_trade:
            bars_in_trade += 1
            if exit_hour_flag[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_trade = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits