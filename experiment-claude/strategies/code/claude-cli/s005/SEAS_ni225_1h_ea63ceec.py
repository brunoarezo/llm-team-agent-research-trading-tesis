import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "us_window_hours": (2, 8, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "asia_hold_hours": (2, 8, "int"),
    "p_stop": (1.0, 4.0, "float"),
    "vol_lookback_days": (10, 40, "int"),
}


def _us_session_return(df, us_window_hours):
    """
    Retorno acumulado de la ventana de N horas antes de la reapertura
    asiática (franja americana), calculado sobre barras ya cerradas.
    Se identifica la barra donde la hora local cambia hacia un valor
    menor que la anterior (proxy de "reapertura de sesión" / cambio de
    día de cotización), y se toma como referencia la última barra antes
    de ese salto. La franja americana es la ventana de us_window_hours
    horas inmediatamente anterior a esa barra.
    """
    hours = df.index.hour
    # marca de barras: True donde la hora "reinicia" respecto a la anterior
    # (proxy de apertura de una nueva sesión de cotización del día)
    hour_prev = pd.Series(hours, index=df.index).shift(1)
    session_reset = (pd.Series(hours, index=df.index) < hour_prev).fillna(False)

    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    # retorno acumulado de las últimas us_window_hours barras cerradas
    # (ventana fija de N horas antes de cada barra, sin usar datos futuros)
    us_session_ret = log_ret.rolling(window=us_window_hours, min_periods=us_window_hours).sum()

    return us_session_ret, session_reset, log_ret


def indicators(df, us_window_hours, k_entry, asia_hold_hours, p_stop, vol_lookback_days):
    us_session_ret, session_reset, log_ret = _us_session_return(df, us_window_hours)

    # desviación típica histórica de esa misma franja (retorno de N horas),
    # medida en barras equivalentes a vol_lookback_days sesiones diarias
    # (asumiendo aprox. 24 barras/día en 1h; se usa un lookback en barras
    # ya cerradas, sin mirar al futuro)
    bars_lookback = max(vol_lookback_days * 24, us_window_hours * 5)
    us_ret_std = us_session_ret.shift(1).rolling(
        window=bars_lookback, min_periods=max(20, us_window_hours * 5)
    ).std()

    # desviación típica diaria de los retornos por barra (proxy simple),
    # usada para el stop de la operación
    daily_vol = log_ret.shift(1).rolling(
        window=vol_lookback_days * 24, min_periods=max(20, vol_lookback_days * 4)
    ).std()

    out = pd.DataFrame(index=df.index)
    out["us_session_ret"] = us_session_ret
    out["us_ret_std"] = us_ret_std
    out["daily_vol"] = daily_vol
    out["session_reset"] = session_reset.astype(float)
    out["entry_threshold"] = -k_entry * us_ret_std
    out["stop_threshold"] = -p_stop * daily_vol
    return out


def generate_signals(df, us_window_hours, k_entry, asia_hold_hours, p_stop, vol_lookback_days):
    ind = indicators(df, us_window_hours, k_entry, asia_hold_hours, p_stop, vol_lookback_days)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session_reset = ind["session_reset"].astype(bool).to_numpy()
    us_session_ret = ind["us_session_ret"].to_numpy()
    entry_threshold = ind["entry_threshold"].to_numpy()
    daily_vol = ind["daily_vol"].to_numpy()
    stop_threshold = ind["stop_threshold"].to_numpy()
    close_arr = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_in_asia = 0

    for i in range(n):
        if in_position:
            bars_in_asia += 1
            # stop de pérdida: retorno de la operación por debajo del tope
            trade_ret = math.log(close_arr[i] / entry_price) if entry_price > 0 and close_arr[i] > 0 else 0.0
            stop_hit = (not np.isnan(stop_threshold[i])) and (trade_ret < stop_threshold[i])
            time_hit = bars_in_asia >= asia_hold_hours

            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_asia = 0
            # no se pueden abrir nuevas entradas mientras hay posición abierta
            continue

        # solo se evalúa entrada justo en la barra de reapertura asiática
        # (barra siguiente al final de la franja americana), usando el
        # retorno acumulado de esa franja ya cerrada
        if not session_reset[i]:
            continue

        # el retorno de la franja americana corresponde a la barra previa
        # (última barra cerrada antes de la reapertura)
        if i == 0:
            continue
        prev_ret = us_session_ret[i - 1]
        prev_thr = entry_threshold[i - 1]

        if np.isnan(prev_ret) or np.isnan(prev_thr):
            continue

        if prev_ret < prev_thr:
            entries_arr[i] = True
            in_position = True
            entry_price = close_arr[i]
            bars_in_asia = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits