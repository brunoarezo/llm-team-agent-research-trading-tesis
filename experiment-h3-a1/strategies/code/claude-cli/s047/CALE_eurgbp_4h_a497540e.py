import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "n_weeks": (8, 40, "int"),
    "hold_bars": (3, 60, "int"),
    "m": (5, 50, "int"),
    "stop_k": (0.5, 3.0, "float"),
}


def indicators(df, k, n_weeks, hold_bars, m, stop_k):
    # hold_bars y stop_k se usan en generate_signals (temporización y stop de
    # salida); aqui se exponen los valores continuos que sostienen la señal
    # de entrada y la salida por media movil.
    idx = df.index
    close = df["close"]

    iso = idx.isocalendar()
    week_id = iso["year"].astype("int64") * 100 + iso["week"].astype("int64")
    week_id = pd.Series(week_id.values, index=idx)

    day_id = pd.Series(idx.normalize(), index=idx)
    is_first_bar_of_day = day_id.ne(day_id.shift(1))
    is_first_bar_of_week = week_id.ne(week_id.shift(1))

    # Cierre de la barra anterior (siempre pasado, causal).
    prev_close = close.shift(1)

    # En la primera barra de cada dia, prev_close es el ultimo cierre del
    # dia anterior ya completado. Propagamos ese valor hacia adelante con
    # ffill (solo usa informacion pasada) para tener, en todo momento, el
    # ultimo cierre del dia de trading previamente cerrado.
    prev_day_close_event = prev_close.where(is_first_bar_of_day)
    completed_day_close = prev_day_close_event.ffill()

    # ret_viernes_raw solo es economicamente el "retorno del viernes"
    # (cierre viernes / cierre jueves - 1) en las barras que son primera
    # barra de la semana; en el resto de barras es un valor intermedio sin
    # interpretacion especial, pero nunca usa datos futuros.
    ret_viernes_raw = prev_close / completed_day_close.shift(1) - 1.0

    n_weeks_i = int(n_weeks)
    weekly_mask = is_first_bar_of_week
    weekly_ret = ret_viernes_raw[weekly_mask]
    # sigma de cada semana usa solo las n_weeks semanas ANTERIORES (shift(1)
    # excluye el propio retorno de esa semana).
    weekly_sigma = weekly_ret.rolling(n_weeks_i, min_periods=n_weeks_i).std().shift(1)

    sigma_weekly = pd.Series(np.nan, index=idx)
    sigma_weekly.loc[weekly_mask] = weekly_sigma.values

    entry_threshold = -float(k) * sigma_weekly

    m_i = int(m)
    sma_exit = close.rolling(m_i, min_periods=m_i).mean()

    out = pd.DataFrame(index=idx)
    out["week_id"] = week_id.astype(float)
    out["is_first_bar_of_week"] = is_first_bar_of_week.astype(float)
    out["prev_close"] = prev_close
    out["completed_day_close"] = completed_day_close
    out["ret_viernes_raw"] = ret_viernes_raw
    out["sigma_weekly"] = sigma_weekly
    out["entry_threshold"] = entry_threshold
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, k, n_weeks, hold_bars, m, stop_k):
    ind = indicators(df, k, n_weeks, hold_bars, m, stop_k)

    idx = df.index
    n = len(df)

    is_week_start = ind["is_first_bar_of_week"].to_numpy(dtype=bool)
    ret_v = ind["ret_viernes_raw"].to_numpy(dtype=float)
    sigma = ind["sigma_weekly"].to_numpy(dtype=float)
    sma_exit = ind["sma_exit"].to_numpy(dtype=float)
    week_id = ind["week_id"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)

    k_f = float(k)
    stop_k_f = float(stop_k)
    hold_bars_i = int(hold_bars)

    # Señal de entrada candidata: viernes anormalmente debil frente a jueves.
    entry_signal = np.zeros(n, dtype=bool)
    for i in range(n):
        if is_week_start[i] and not np.isnan(sigma[i]) and not np.isnan(ret_v[i]):
            if ret_v[i] < -k_f * sigma[i]:
                entry_signal[i] = True

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_week = np.nan
    entry_sigma = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = open_[i]
                entry_week = week_id[i]
                entry_sigma = sigma[i]
        else:
            bars_held = i - entry_idx
            price = close[i]
            ret_since_entry = price / entry_price - 1.0
            sma_val = sma_exit[i]

            cond_hold = bars_held >= hold_bars_i
            cond_ma = (not np.isnan(sma_val)) and (price >= sma_val)
            cond_stop = (not np.isnan(entry_sigma)) and (
                ret_since_entry <= -stop_k_f * entry_sigma
            )
            cond_week_end = week_id[i] != entry_week

            if cond_hold or cond_ma or cond_stop or cond_week_end:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_week = np.nan
                entry_sigma = np.nan

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits