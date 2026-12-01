import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "theta": (0.05, 0.45, "float"),
}

SIGMA_WINDOW = 120
MIN_HOLD = 8
MAX_HOLD = 14


def _session_hour(df):
    return df.index.hour


def _opening_level(df):
    # Nivel: high de la barra de las 16:00 de broker (primera barra del contado),
    # fijado al cierre de esa barra, dentro de cada dia de broker.
    hour = _session_hour(df)
    day = df.index.normalize()
    is_open_bar = (hour == 16)
    high_at_open = df["high"].where(is_open_bar)
    # Propagar el nivel dentro del mismo dia de broker, hacia adelante,
    # sin usar informacion futura (ffill solo usa valores ya ocurridos).
    level = high_at_open.groupby(day).ffill()
    return level


def indicators(df, theta):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    sigma_fija = log_ret.rolling(SIGMA_WINDOW).std().shift(1)

    nivel = _opening_level(df)

    hour = pd.Series(_session_hour(df), index=df.index)
    day = df.index.normalize()

    umbral_entrada = nivel * (1.0 + theta * sigma_fija)

    out = pd.DataFrame(index=df.index)
    out["sigma_fija"] = sigma_fija
    out["nivel"] = nivel
    out["umbral_entrada"] = umbral_entrada
    out["hour"] = hour.values
    out["day"] = day
    return out


def generate_signals(df, theta):
    ind = indicators(df, theta)

    close = df["close"]
    hour = ind["hour"]
    nivel = ind["nivel"]
    umbral_entrada = ind["umbral_entrada"]
    day = ind["day"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_hours = {18, 20}
    exit_check_hours = {16, 18, 20}

    in_position = False
    entry_idx = -1
    entry_day = None
    entered_this_day = set()

    hour_vals = hour.values
    day_vals = day.values
    close_vals = close.values
    nivel_vals = nivel.values
    umbral_vals = umbral_entrada.values

    for i in range(n):
        h = hour_vals[i]
        d = day_vals[i]

        if in_position:
            bars_held = i - entry_idx
            lvl = nivel_vals[i]
            level_lost = (not np.isnan(lvl)) and (close_vals[i] < lvl) and (h in exit_check_hours)
            time_exit_due = (bars_held >= MIN_HOLD) and (h in exit_check_hours)
            forced_exit = (bars_held >= MAX_HOLD) and (h in exit_check_hours)

            if level_lost or time_exit_due or forced_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_day = None
            continue

        if h not in entry_hours:
            continue
        if d in entered_this_day:
            continue

        lvl = nivel_vals[i]
        umb = umbral_vals[i]
        if np.isnan(lvl) or np.isnan(umb):
            continue

        if close_vals[i] > umb:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_day = d
            entered_this_day.add(d)

    return entries, exits