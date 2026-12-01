import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g_min": (0.0010, 0.0080, "float"),   # hueco bajista mínimo (fracción), p.ej. 0.0025 = 0.25%
    "m_bars": (4, 16, "int"),             # nº de barras de 15min tras la apertura para salir por tiempo (~8 = 2h)
    "pos_min": (0.30, 0.70, "float"),     # posición mínima del cierre de la 1ª barra dentro de su rango (0.5 = punto medio)
}


def indicators(df, g_min, m_bars, pos_min):
    idx = df.index
    day_id = pd.Series(idx.date, index=idx)

    # Nº de barra dentro de cada sesión (1 = primera barra del día)
    bar_num = df.groupby(day_id).cumcount() + 1
    first_bar_mask = bar_num == 1

    # Cierre de la última barra de cada sesión, y su versión "desplazada un día"
    # (el cierre de la sesión ANTERIOR), usando solo información ya cerrada.
    daily_last_close = df.groupby(day_id)["close"].last()
    prev_day_last_close = daily_last_close.shift(1)
    prev_close = day_id.map(prev_day_last_close)

    # Valores de la primera barra de la sesión, propagados hacia adelante
    # dentro del propio día (conocidos desde el cierre de esa primera barra).
    first_open = df["open"].where(first_bar_mask)
    first_close = df["close"].where(first_bar_mask)
    first_high = df["high"].where(first_bar_mask)
    first_low = df["low"].where(first_bar_mask)

    first_open_ff = first_open.groupby(day_id).ffill()
    first_close_ff = first_close.groupby(day_id).ffill()
    first_high_ff = first_high.groupby(day_id).ffill()
    first_low_ff = first_low.groupby(day_id).ffill()

    gap = first_open_ff / prev_close - 1
    first_range = (first_high_ff - first_low_ff).replace(0, np.nan)
    close_pos = (first_close_ff - first_low_ff) / first_range

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num
    out["gap"] = gap
    out["prev_close"] = prev_close
    out["first_close"] = first_close_ff
    out["first_low"] = first_low_ff
    out["close_pos"] = close_pos
    return out


def generate_signals(df, g_min, m_bars, pos_min):
    ind = indicators(df, g_min, m_bars, pos_min)

    first_bar_mask = ind["bar_num"] == 1

    entry_condition = (
        first_bar_mask
        & (ind["gap"] < -g_min)
        & (ind["close_pos"] > pos_min)
    )
    entries = entry_condition.fillna(False).astype(bool)

    time_exit = ind["bar_num"] >= m_bars
    recovery_exit = df["close"] >= ind["prev_close"]
    stop_exit = df["close"] < ind["first_low"]

    exits = (time_exit | recovery_exit | stop_exit).fillna(False).astype(bool)

    return entries, exits