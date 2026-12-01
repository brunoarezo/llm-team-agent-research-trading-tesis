import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (8, 60, "int"),
    "disloc": (0.5, 3.0, "float"),
    "entry_hour": (0, 12, "int"),
    "exit_hour": (0, 12, "int"),
    "hold_days": (1, 4, "int"),
}


def _weekly_context(df_a, df_b):
    idx = df_a.index
    dow = idx.dayofweek
    week = idx.isocalendar().year.astype(str) + "-" + idx.isocalendar().week.astype(str)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Cierre del viernes anterior (último valor disponible antes de que
    # empiece la semana en curso), propagado hacia adelante sin usar futuro.
    is_new_week = pd.Series(week, index=idx).ne(pd.Series(week, index=idx).shift(1))
    last_a = log_a.where(is_new_week.shift(-1).fillna(False).astype(bool) == False, np.nan)
    # Construimos el ancla como el ultimo close antes del cambio de semana,
    # usando shift(1) sobre una marca "fin de semana anterior".
    prev_week_end_a = log_a.shift(1).where(is_new_week, np.nan).ffill()
    prev_week_end_b = log_b.shift(1).where(is_new_week, np.nan).ffill()

    ret_a = log_a - prev_week_end_a
    ret_b = log_b - prev_week_end_b
    d = ret_a - ret_b

    return dow, week, d


def indicators(df_a, df_b, vol_n, disloc, entry_hour, exit_hour, hold_days):
    dow, week, d = _weekly_context(df_a, df_b)
    idx = df_a.index

    is_monday_entry = (dow == 0) & (idx.hour == entry_hour)

    # Valor de d en la barra de entrada del lunes, propagado hasta la
    # siguiente entrada (solo con datos ya materializados).
    d_monday = d.where(is_monday_entry, np.nan).ffill()
    week_of_monday = pd.Series(week, index=idx).where(is_monday_entry, np.nan).ffill()

    # Serie de "d de lunes" por semana, una observacion por semana cerrada,
    # para construir la desviacion tipica historica sin mirar el futuro.
    monday_d_series = d.where(is_monday_entry)
    monday_d_by_week = monday_d_series.dropna()
    # std movil calculada solo con lunes anteriores ya cerrados (shift(1)
    # evita incluir el lunes actual en su propio umbral).
    rolling_std_at_monday = monday_d_by_week.rolling(vol_n, min_periods=max(3, vol_n // 3)).std().shift(1)
    # Propagamos ese umbral (fijado el lunes de entrada) durante toda la semana.
    std_full = rolling_std_at_monday.reindex(idx, method="ffill")

    threshold = disloc * std_full

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a_full = df_a["close"].pipe(lambda s: np.log(s)) - np.log(df_a["close"])  # placeholder overwritten below
    out["d"] = d
    out["d_monday"] = d_monday
    out["week_of_monday"] = week_of_monday
    out["rolling_std_threshold_base"] = std_full
    out["threshold"] = threshold
    out["dow"] = dow
    out["hour"] = idx.hour
    return out


def generate_signals(df_a, df_b, vol_n, disloc, entry_hour, exit_hour, hold_days):
    dow, week, d = _weekly_context(df_a, df_b)
    idx = df_a.index

    is_monday_entry_bar = (dow == 0) & (idx.hour == entry_hour)

    monday_d_series = d.where(is_monday_entry_bar)
    monday_d_by_week = monday_d_series.dropna()
    rolling_std_at_monday = monday_d_by_week.rolling(vol_n, min_periods=max(3, vol_n // 3)).std().shift(1)
    std_full = rolling_std_at_monday.reindex(idx, method="ffill")
    threshold = disloc * std_full

    # Dia y hora de salida objetivo: hold_days despues del lunes (0=lunes),
    # a la hora exit_hour. hold_days=2 -> miercoles.
    exit_dow = min(4, hold_days)  # nunca mas alla del viernes de la misma semana
    is_exit_bar = (dow == exit_dow) & (idx.hour == exit_hour)

    valid = is_monday_entry_bar & threshold.notna() & d.notna()

    long_entries = valid & (d < -threshold)
    short_entries = valid & (d > threshold)

    n = len(idx)
    long_exits = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    week_arr = week.to_numpy()
    dow_arr = dow.to_numpy()
    hour_arr = idx.hour.to_numpy()
    d_arr = d.to_numpy()

    long_entry_arr = long_entries.to_numpy()
    short_entry_arr = short_entries.to_numpy()
    long_exit_arr = np.zeros(n, dtype=bool)
    short_exit_arr = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    entry_week = None

    for i in range(n):
        w = week_arr[i]

        if in_long or in_short:
            crossed_zero = False
            if in_long and d_arr[i] >= 0:
                crossed_zero = True
            if in_short and d_arr[i] <= 0:
                crossed_zero = True

            is_scheduled_exit = (dow_arr[i] == exit_dow) and (hour_arr[i] == exit_hour) and (w == entry_week)

            if crossed_zero or is_scheduled_exit:
                if in_long:
                    long_exit_arr[i] = True
                if in_short:
                    short_exit_arr[i] = True
                in_long = False
                in_short = False
                entry_week = None
                # no permitir reentrada en la misma barra de salida
                continue

        if not in_long and not in_short:
            if long_entry_arr[i]:
                in_long = True
                entry_week = w
            elif short_entry_arr[i]:
                in_short = True
                entry_week = w

    long_exits = pd.Series(long_exit_arr, index=idx)
    short_exits = pd.Series(short_exit_arr, index=idx)

    # Aseguramos exclusividad estricta señal a señal.
    long_entries = long_entries & ~short_entries
    short_entries = short_entries & ~long_entries

    return long_entries, long_exits, short_entries, short_exits