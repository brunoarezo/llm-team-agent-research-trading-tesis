import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 22, "int"),
    "hora_salida": (6, 16, "int"),
    "hold_max": (6, 60, "int"),
    "umbral_debilidad": (-2.0, 99.0, "float"),
}


def _session_return_since_friday_open(df):
    """Retorno acumulado desde la apertura de la sesión del viernes hasta
    la barra actual (incluida), usando solo datos ya cerrados."""
    dow = df.index.dayofweek
    is_friday = dow == 4

    close = df["close"].to_numpy()
    n = len(df)
    friday_open = np.full(n, np.nan)

    last_open = np.nan
    prev_dow = -1
    open_vals = df["open"].to_numpy()
    for i in range(n):
        if is_friday[i] and prev_dow != 4:
            last_open = open_vals[i]
        friday_open[i] = last_open if is_friday[i] else np.nan
        prev_dow = dow[i]

    with np.errstate(invalid="ignore", divide="ignore"):
        sess_ret = (close - friday_open) / friday_open

    return pd.Series(sess_ret, index=df.index)


def indicators(df, hora_entrada, hora_salida, hold_max, umbral_debilidad):
    dow = df.index.dayofweek
    hour = df.index.hour

    sess_ret = _session_return_since_friday_open(df)

    ret = df["close"].pct_change()
    roll_std = ret.rolling(100, min_periods=20).std()
    sess_ret_z = sess_ret / roll_std.replace(0, np.nan)

    is_friday_entry_hour = pd.Series(
        (dow == 4) & (hour >= hora_entrada), index=df.index
    )
    is_monday_exit_hour = pd.Series(
        (dow == 0) & (hour >= hora_salida), index=df.index
    )

    out = pd.DataFrame(
        {
            "session_return_since_friday_open": sess_ret,
            "session_return_zscore": sess_ret_z,
            "is_friday_entry_window": is_friday_entry_hour.astype(float),
            "is_monday_exit_window": is_monday_exit_hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, hold_max, umbral_debilidad):
    ind = indicators(df, hora_entrada, hora_salida, hold_max, umbral_debilidad)

    dow = df.index.dayofweek
    hour = df.index.hour

    friday_window = (dow == 4) & (hour >= hora_entrada)
    monday_window = (dow == 0) & (hour >= hora_salida)

    # Semana ISO para agrupar: usamos (year, week) del índice
    iso = df.index.isocalendar()
    week_key = iso["year"].astype(str) + "-" + iso["week"].astype(str)
    week_key = pd.Series(week_key.values, index=df.index)

    friday_window_s = pd.Series(friday_window, index=df.index)
    # Primera barra que cumple la ventana de entrada en cada semana
    is_first_in_week = friday_window_s & (
        ~friday_window_s.groupby(week_key).cumsum().shift(1).fillna(0).astype(bool)
        | (friday_window_s.groupby(week_key).cumcount() == 0)
    )
    # Más simple y robusto: marcar la primera ocurrencia True por semana
    first_true_mask = pd.Series(False, index=df.index)
    seen_weeks = set()
    for idx, (wk, val) in zip(df.index, zip(week_key.values, friday_window_s.values)):
        if val and wk not in seen_weeks:
            first_true_mask.loc[idx] = True
            seen_weeks.add(wk)

    sess_z = ind["session_return_zscore"]
    debilidad_ok = sess_z < umbral_debilidad
    # Si no hay zscore válido (NaN), no bloquear cuando el umbral es muy alto
    debilidad_ok = debilidad_ok.fillna(umbral_debilidad >= 50.0)

    entries = first_true_mask & debilidad_ok

    # Salida: primera barra lunes >= hora_salida tras una entrada activa,
    # o hold_max barras tras la entrada si no hay lunes disponible.
    n = len(df)
    entries_arr = entries.to_numpy()
    monday_window_arr = monday_window
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if monday_window_arr[i] or bars_since_entry >= hold_max:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        if entries_arr[i] and not in_position:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits