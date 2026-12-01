import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (1, 3, "int"),      # 0=lunes ... 4=viernes; rango martes-jueves (arranque de semana ya cerrado)
    "atr_n": (5, 30, "int"),           # periodo del ATR diario usado como normalizador
    "umbral_ret": (0.1, 2.0, "float"), # caida minima (en ATR diario) desde el viernes previo hasta el dia anterior
    "hold_dias": (1, 5, "int"),        # dias de sesion en holding tras la entrada
    "sal_ret": (0.3, 4.0, "float"),    # take profit, en multiplos de ATR diario, sobre el retorno desde la entrada
}


def _daily_features(df, atr_n):
    """Construye, a partir de las barras intradia, una serie diaria causal:
    cierre diario, ATR diario y el 'ancla' (cierre de la ultima sesion de la
    semana previa). Todo se calcula por dia YA CERRADO, sin usar informacion
    de dias futuros ni del dia en curso todavia incompleto."""
    dates = df.index.normalize()

    day_close = df["close"].groupby(dates).last()
    day_high = df["high"].groupby(dates).max()
    day_low = df["low"].groupby(dates).min()

    iso = df.index.isocalendar()
    week_id_bar = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    day_week = pd.Series(week_id_bar.values, index=df.index).groupby(dates).first()

    prev_day_close = day_close.shift(1)
    tr = pd.concat(
        [
            day_high - day_low,
            (day_high - prev_day_close).abs(),
            (day_low - prev_day_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()

    # cierre de la ultima sesion de la semana ANTERIOR (el "viernes previo"),
    # usando solo semanas ya completadas antes de la semana actual.
    weekly_close = day_close.groupby(day_week).last()
    anchor_by_week = weekly_close.shift(1)
    anchor_close_daily = day_week.map(anchor_by_week)

    # valores "ya cerrados" del dia anterior, para usarlos en las barras del dia siguiente
    prev_close_d = day_close.shift(1)
    prev_atr_d = atr_daily.shift(1)

    return dates, prev_close_d, prev_atr_d, anchor_close_daily


def indicators(df, dia_entrada, atr_n, umbral_ret, hold_dias, sal_ret):
    dates, prev_close_d, prev_atr_d, anchor_close_daily = _daily_features(df, atr_n)

    prev_close = dates.map(prev_close_d)
    prev_atr = dates.map(prev_atr_d)
    anchor_close = dates.map(anchor_close_daily)

    ret_atr = (prev_close - anchor_close) / prev_atr

    dates_series = pd.Series(dates, index=df.index)
    first_of_day = (dates_series != dates_series.shift(1)).fillna(True)

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = prev_close
    out["prev_atr"] = prev_atr
    out["anchor_close"] = anchor_close
    out["ret_atr"] = ret_atr
    out["weekday"] = dates.dayofweek.astype(float)
    out["first_of_day"] = first_of_day.astype(float)
    return out


def generate_signals(df, dia_entrada, atr_n, umbral_ret, hold_dias, sal_ret):
    ind = indicators(df, dia_entrada, atr_n, umbral_ret, hold_dias, sal_ret)

    first_of_day = ind["first_of_day"].astype(bool)
    weekday = ind["weekday"]
    ret_atr = ind["ret_atr"]

    entry_mask = (
        first_of_day
        & (weekday == float(dia_entrada))
        & (ret_atr < -umbral_ret)
    ).fillna(False)

    n = len(df)
    close_arr = df["close"].values
    prev_atr_arr = ind["prev_atr"].values

    dates_arr = df.index.normalize().values
    day_id = pd.factorize(dates_arr, sort=False)[0]

    first_of_day_arr = first_of_day.values
    positions = np.arange(n)
    day_start_positions = positions[first_of_day_arr]
    n_days = len(day_start_positions)

    entry_positions = positions[entry_mask.values]

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    last_exit_pos = -1
    for i in entry_positions:
        if i <= last_exit_pos:
            continue  # todavia en una operacion abierta: sin solapes

        atr_ref = prev_atr_arr[i]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            continue

        entry_price = close_arr[i]
        d_entry = day_id[i]
        target_day = d_entry + hold_dias

        if target_day < n_days:
            start_t = day_start_positions[target_day]
            if (target_day + 1) < n_days:
                end_t = day_start_positions[target_day + 1] - 1
            else:
                end_t = n - 1
        else:
            end_t = n - 1

        exit_pos = None
        for j in range(i + 1, end_t + 1):
            if close_arr[j] - entry_price >= sal_ret * atr_ref:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end_t

        entries_out[i] = True
        exits_out[exit_pos] = True
        last_exit_pos = exit_pos

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits