import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_thresh": (0.005, 0.05, "float"),
    "trend_window": (20, 200, "int"),
    "hold_bars": (6, 48, "int"),
    "take": (1.0, 5.0, "float"),
    "stop": (1.0, 5.0, "float"),
}


def _weekly_return_for_monday(df):
    """
    Calcula, por fecha calendario, el retorno log del fin de semana
    (cierre del domingo / cierre del viernes), y lo reubica en la fecha
    del lunes siguiente (valor ya conocido al abrir el lunes, sin
    información futura).
    """
    close = df["close"]
    cal_dates = pd.Index(df.index.date)

    daily_close = close.groupby(cal_dates).last()
    daily_close.index = pd.to_datetime(daily_close.index)
    daily_close = daily_close.sort_index()

    friday_close = daily_close.shift(2)
    wk_ret_daily = np.log(daily_close / friday_close)

    is_sunday = daily_close.index.dayofweek == 6
    wk_ret_daily = wk_ret_daily.where(is_sunday)

    # el valor calculado en domingo queda disponible desde el lunes
    wk_ret_for_monday = wk_ret_daily.shift(1)

    date_index = pd.Series(pd.to_datetime(cal_dates), index=df.index)
    mapped = date_index.map(wk_ret_for_monday)
    mapped.index = df.index
    return mapped.astype(float)


def indicators(df, ret_thresh, trend_window, hold_bars, take, stop):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    trend_window = int(trend_window)
    hold_bars = int(hold_bars)

    trend_ma = close.rolling(window=trend_window, min_periods=trend_window).mean()
    sigma_daily = log_ret.rolling(window=24 * 7, min_periods=24 * 7).std() * math.sqrt(24)

    wk_ret = _weekly_return_for_monday(df)

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "wk_ret": wk_ret,
            "trend_ma": trend_ma,
            "sigma_daily": sigma_daily,
            "dow": dow.astype(float),
            "close_over_trend": close - trend_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_thresh, trend_window, hold_bars, take, stop):
    hold_bars = int(hold_bars)
    n = len(df)

    ind = indicators(df, ret_thresh, trend_window, hold_bars, take, stop)
    wk_ret = ind["wk_ret"]
    trend_ma = ind["trend_ma"]
    sigma_daily = ind["sigma_daily"]

    close = df["close"]
    dow = pd.Series(df.index.dayofweek, index=df.index)
    dow_prev = dow.shift(1)

    first_monday_bar = (dow == 0) & (dow_prev == 6)

    entry_cond = first_monday_bar & (wk_ret < -ret_thresh) & (close > trend_ma)
    entry_cond = entry_cond.fillna(False)

    # arrays frescos y con dueño propio: evita el error de "read-only"
    # que aparece al reutilizar vistas numpy no escribibles.
    close_arr = close.to_numpy(dtype=float, copy=True)
    sigma_arr = sigma_daily.to_numpy(dtype=float, copy=True)
    entry_positions = np.flatnonzero(entry_cond.to_numpy(dtype=bool, copy=True))

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            continue

        sigma = sigma_arr[pos]
        if not np.isfinite(sigma) or sigma <= 0:
            continue

        entries_arr[pos] = True
        entry_price = close_arr[pos]

        exit_pos = min(pos + hold_bars, n - 1)
        upper_bound = min(pos + hold_bars, n - 1)
        for j in range(pos + 1, upper_bound + 1):
            cum_ret = math.log(close_arr[j] / entry_price)
            if cum_ret >= take * sigma or cum_ret <= -stop * sigma:
                exit_pos = j
                break

        exits_arr[exit_pos] = True
        last_exit_pos = exit_pos

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits