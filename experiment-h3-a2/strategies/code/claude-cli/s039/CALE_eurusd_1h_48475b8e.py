import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (5, 12, "int"),
    "umbral_ret": (0.001, 0.02, "float"),
    "hold_bars": (4, 48, "int"),
    "n_stop": (5, 60, "int"),
    "dias_max": (1, 3, "int"),
}


def _prev_session_return(df):
    # Retorno de la sesion diaria previa (ya cerrada), sin usar datos futuros.
    daily = df['close'].resample('1D').agg(['first', 'last'])
    daily_ret = (daily['last'] - daily['first']) / daily['first']
    prev_ret = daily_ret.shift(1)
    prev_ret_hourly = prev_ret.reindex(df.index.normalize())
    prev_ret_hourly.index = df.index
    return prev_ret_hourly


def indicators(df, hora_entrada, umbral_ret, hold_bars, n_stop, dias_max):
    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.dayofweek, index=df.index)
    prev_ret = _prev_session_return(df)
    # Maxima de las n_stop barras previas, excluyendo la barra actual (shift(1)).
    stop_level = df['high'].rolling(window=n_stop, min_periods=n_stop).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out['hour'] = hour
    out['weekday'] = weekday
    out['prev_session_ret'] = prev_ret
    out['stop_level'] = stop_level
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, n_stop, dias_max):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, n_stop, dias_max)

    time_ok = ind['hour'] == hora_entrada
    day_ok = ind['weekday'] < dias_max  # 0=lunes, 1=martes, 2=miercoles
    prev_ret = ind['prev_session_ret']
    shock_ok = (prev_ret < 0) & (prev_ret.abs() < umbral_ret)

    raw_entry = (time_ok & day_ok & shock_ok).fillna(False)

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    raw_entry_vals = raw_entry.to_numpy()
    stop_level_vals = ind['stop_level'].to_numpy()
    close_vals = df['close'].to_numpy()

    in_position = False
    bars_in_trade = 0
    stop_ref = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_list[i] = True
                in_position = True
                bars_in_trade = 0
                stop_ref = stop_level_vals[i]
        else:
            bars_in_trade += 1
            breakout = (not math.isnan(stop_ref)) and (close_vals[i] > stop_ref)
            timeout = bars_in_trade >= hold_bars
            if breakout or timeout:
                exits_list[i] = True
                in_position = False
                bars_in_trade = 0
                stop_ref = np.nan

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)
    return entries, exits