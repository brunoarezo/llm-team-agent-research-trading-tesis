import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sem_thr": (0.005, 0.05, "float"),
    "n_conf": (2, 10, "int"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_period": (7, 21, "int"),
}


def _weekly_prior_return(df):
    """
    Para cada barra, calcula el retorno de la ULTIMA semana calendario
    completamente cerrada respecto de la semana calendario anterior a ella,
    usando solo cierres ya conocidos hasta la barra actual (sin lookahead).
    """
    close = df["close"]
    iso = df.index.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_key = pd.Series(week_key.values, index=df.index)

    # cierre de la ultima barra de cada semana (conocido solo al terminar la semana)
    last_close_per_week = close.groupby(week_key).last()
    week_order = pd.Series(week_key.unique())

    # mapa semana -> cierre de la semana anterior (por orden de aparicion)
    week_close_ordered = last_close_per_week.reindex(week_order.values)
    prev_week_close = week_close_ordered.shift(1)
    prev2_week_close = week_close_ordered.shift(2)

    ret_por_semana = (prev_week_close / prev2_week_close - 1.0)
    ret_por_semana.index = week_order.values

    # cada barra hereda el retorno de la semana previa a SU semana,
    # pero solo puede "conocerlo" una vez que su propia semana ya empezo
    # y la semana previa ya cerro del todo (esto ya lo garantiza el shift).
    r_sem_por_barra = week_key.map(ret_por_semana)
    r_sem_por_barra.index = df.index
    return r_sem_por_barra, week_key


def _first_bar_of_week_flag(week_key):
    week_key = pd.Series(week_key.values, index=week_key.index) if hasattr(week_key, "values") else week_key
    is_first = week_key.ne(week_key.shift(1))
    is_first.iloc[0] = True
    return is_first


def indicators(df, sem_thr, n_conf, hold_bars, stop_atr, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    r_sem, week_key = _weekly_prior_return(df)
    is_first_bar_week = _first_bar_of_week_flag(week_key)

    rolling_min_conf = close.rolling(window=n_conf, min_periods=n_conf).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["r_sem"] = r_sem
    out["is_first_bar_week"] = is_first_bar_week.astype(float)
    out["rolling_min_conf"] = rolling_min_conf
    out["atr"] = atr
    out["week_key"] = week_key.astype(float)
    return out


def generate_signals(df, sem_thr, n_conf, hold_bars, stop_atr, atr_period):
    ind = indicators(df, sem_thr, n_conf, hold_bars, stop_atr, atr_period)
    close = df["close"]
    low = df["low"]

    r_sem = ind["r_sem"]
    is_first_bar_week = ind["is_first_bar_week"] > 0.5
    rolling_min_conf = ind["rolling_min_conf"]
    atr = ind["atr"]

    entry_cond = (
        is_first_bar_week
        & r_sem.notna()
        & (r_sem <= -sem_thr)
        & rolling_min_conf.notna()
        & (close > rolling_min_conf)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = (not np.isnan(stop_price)) and (low_arr[i] <= stop_price)
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
                stop_price = np.nan
            continue

        if entry_cond_arr[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            entry_price = close_arr[i]
            atr_i = atr_arr[i]
            if np.isnan(atr_i):
                stop_price = -np.inf
            else:
                stop_price = entry_price - stop_atr * atr_i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s