import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (2, 10, "int"),
    "k_ret": (-0.05, 0.02, "float"),
    "hold_bars": (1, 10, "int"),
    "k_stop": (0.5, 4.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _last_bar_of_week_flag(df):
    # Determina causalmente si la barra actual es la ultima negociada de la
    # semana (viernes) usando SOLO la marca temporal de la barra actual y el
    # historial pasado: no se mira ninguna barra futura.
    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Hora de la barra solo en dias viernes (weekday == 4), NaN el resto.
    fri_hour = hour.where(weekday == 4)

    # Maximo acumulado (causal) de la hora observada en viernes hasta la
    # barra actual inclusive. expanding().max() con skipna=True solo usa
    # observaciones pasadas y la actual, nunca futuras.
    running_max_fri_hour = fri_hour.expanding().max()

    is_friday = weekday == 4
    is_last_bar = is_friday & (hour >= running_max_fri_hour)
    return weekday, is_last_bar.fillna(False)


def indicators(df, n_ret, k_ret, hold_bars, k_stop, n_atr):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    ret_prev = df["close"].pct_change(n_ret)

    weekday, last_bar_of_week = _last_bar_of_week_flag(df)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_prev"] = ret_prev
    out["weekday"] = weekday.astype(float)
    out["last_bar_of_week"] = last_bar_of_week.astype(float)
    return out


def generate_signals(df, n_ret, k_ret, hold_bars, k_stop, n_atr):
    ind = indicators(df, n_ret, k_ret, hold_bars, k_stop, n_atr)
    atr = ind["atr"]
    ret_prev = ind["ret_prev"]
    weekday = ind["weekday"].astype(int)
    last_bar_of_week = ind["last_bar_of_week"].astype(bool)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_arr = atr.to_numpy()
    ret_arr = ret_prev.to_numpy()
    lbw_arr = last_bar_of_week.to_numpy()
    wd_arr = weekday.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = 0.0
    atr_at_entry = 0.0
    waiting_for_week_start = False
    week_started = False
    bars_since_week_start = 0

    for i in range(n):
        if not in_position:
            cond_ret = (not np.isnan(ret_arr[i])) and (ret_arr[i] < k_ret)
            cond_atr = not np.isnan(atr_arr[i])
            if lbw_arr[i] and cond_ret and cond_atr:
                entries[i] = True
                in_position = True
                entry_low = low[i]
                atr_at_entry = atr_arr[i]
                waiting_for_week_start = True
                week_started = False
                bars_since_week_start = 0
        else:
            # Deteccion causal del inicio de la semana siguiente: el dia de
            # la semana retrocede respecto a la barra anterior (p.ej. de
            # viernes=4 a lunes=0), usando solo datos ya conocidos.
            if waiting_for_week_start and i > 0 and wd_arr[i] < wd_arr[i - 1]:
                waiting_for_week_start = False
                week_started = True
                bars_since_week_start = 0

            if week_started:
                bars_since_week_start += 1

            stop_price = entry_low - k_stop * atr_at_entry
            hit_stop = close[i] < stop_price
            hit_hold = week_started and bars_since_week_start >= hold_bars

            if hit_stop or hit_hold:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits