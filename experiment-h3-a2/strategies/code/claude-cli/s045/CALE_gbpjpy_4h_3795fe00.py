import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "entry_hour": (0, 20, "int"),
    "hold_bars": (2, 24, "int"),
    "atr_period": (5, 30, "int"),
    "stop_atr": (0.5, 6.0, "float"),
    "friday_ret_threshold": (-0.02, 0.02, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def _atr(df, atr_period):
    tr = _true_range(df)
    return tr.rolling(window=atr_period, min_periods=atr_period).mean()


def _friday_ret_prev(df):
    """
    Retorno del último viernes ya CERRADO (close_viernes/open_viernes - 1),
    propagado de forma causal a las barras siguientes.

    Construcción sin fuga de futuro:
    - Se agrega a nivel diario (open/close del día).
    - El retorno de un viernes solo se calcula con el open y el close de
      ESE MISMO día (ambos ya observados cuando el día termina).
    - Ese valor diario se desplaza UNA posición hacia adelante en la serie
      de días de trading (shift(1)): así el propio viernes nunca ve su
      resultado (queda NaN hasta que se re-rellena con el viernes anterior),
      y recién el primer día hábil siguiente (lunes) puede verlo, momento
      en el que ya ocurrió por completo.
    - ffill() propaga ese último viernes cerrado hasta el próximo viernes.
    """
    day = pd.Series(df.index.date, index=df.index)

    daily_open = df.groupby(day)["open"].first()
    daily_close = df.groupby(day)["close"].last()
    # groupby sobre `day` ya deja el índice ordenado ascendente por fecha.
    idx_ts = pd.to_datetime(daily_open.index)
    dow = idx_ts.dayofweek.values

    fri_ret = pd.Series(np.nan, index=daily_open.index)
    is_fri = dow == 4
    fri_ret.iloc[np.where(is_fri)[0]] = (
        daily_close.values[is_fri] / daily_open.values[is_fri] - 1.0
    )

    # Desplaza 1 día de trading hacia adelante: el propio viernes queda NaN,
    # y el primer día siguiente (normalmente el lunes) hereda su valor.
    fri_ret_prev_daily = fri_ret.shift(1).ffill()

    return day.map(fri_ret_prev_daily)


def indicators(df, entry_hour, hold_bars, atr_period, stop_atr, friday_ret_threshold):
    atr = _atr(df, atr_period)
    tr = _true_range(df)
    friday_ret_prev = _friday_ret_prev(df)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["friday_ret_prev"] = friday_ret_prev
    return out


def generate_signals(df, entry_hour, hold_bars, atr_period, stop_atr, friday_ret_threshold):
    n = len(df)
    atr = _atr(df, atr_period)
    friday_ret_prev = _friday_ret_prev(df)

    iso = df.index.isocalendar()
    week_id = (iso["year"].astype(int) * 100 + iso["week"].astype(int))
    week_id.index = df.index

    day = pd.Series(df.index.date, index=df.index)
    first_day_of_week = day.groupby(week_id).transform("first")
    is_week_start_day = day == first_day_of_week

    hour_ok = pd.Series(df.index.hour, index=df.index) >= entry_hour
    candidate = is_week_start_day & hour_ok
    candidate_rank = candidate.groupby(week_id).cumsum()
    is_first_candidate = candidate & (candidate_rank == 1)

    entries = (
        is_first_candidate
        & friday_ret_prev.notna()
        & (friday_ret_prev <= friday_ret_threshold)
    )

    week_arr = week_id.values
    dow_arr = df.index.dayofweek.values
    close_arr = df["close"].values
    low_arr = df["low"].values
    atr_arr = atr.values

    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.values)
    last_exit_pos = -1

    for i in entry_positions:
        if i <= last_exit_pos:
            continue

        entry_price = close_arr[i]
        atr_val = atr_arr[i]
        if np.isnan(atr_val):
            stop_level = -np.inf
        else:
            stop_level = entry_price - stop_atr * atr_val

        # Tope de salida forzada: cierre del miércoles de la MISMA semana
        # (o el último bar lunes/martes/miércoles disponible esa semana).
        wed_cap = i
        j = i
        wk = week_arr[i]
        while j < n and week_arr[j] == wk:
            if dow_arr[j] <= 2:
                wed_cap = j
            j += 1

        exit_pos = min(i + hold_bars, n - 1, wed_cap)

        final_exit = exit_pos
        for k in range(i + 1, exit_pos + 1):
            if low_arr[k] <= stop_level:
                final_exit = k
                break

        if final_exit <= i:
            final_exit = min(i + 1, n - 1)

        exits_arr[final_exit] = True
        last_exit_pos = final_exit

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits