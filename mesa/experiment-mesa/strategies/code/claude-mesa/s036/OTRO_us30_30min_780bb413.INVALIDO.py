import numpy as np
import pandas as pd
from datetime import time as dtime

PARAM_SPACE = {
    "atr_n": (15, 150, "int"),
    "thr_open": (0.3, 3.0, "float"),
    "hold_max": (1, 2, "int"),
}


def _session_markers(df):
    """Devuelve máscaras booleanas (pd.Series) para la primera barra de
    contado (cierra 16:30), la barra de entrada candidata (cierra 21:30) y la
    última barra de contado (cierra 23:00), todas en hora de broker."""
    t = pd.Series(df.index.time, index=df.index)
    is_first = (t == dtime(16, 30))
    is_entry_bar = (t == dtime(21, 30))
    is_last = (t == dtime(23, 0))
    return is_first, is_entry_bar, is_last


def indicators(df, atr_n, thr_open, hold_max):
    is_first, is_entry_bar, is_last = _session_markers(df)

    day = pd.Series(df.index.date, index=df.index)

    # Precio de apertura/cierre de la primera barra de hoy, propagado hacia
    # adelante dentro del mismo dia natural (causal: la primera barra ya
    # cerro antes de que se propague).
    first_open_raw = df["open"].where(is_first)
    first_close_raw = df["close"].where(is_first)
    first_open_ffill = first_open_raw.groupby(day).ffill()
    first_close_ffill = first_close_raw.groupby(day).ffill()

    # Valido solo desde la primera barra del dia en adelante.
    after_first = (is_first.groupby(day).cumsum() > 0)

    r_open_bar = np.log(first_close_ffill / first_open_ffill)
    r_open_bar = r_open_bar.where(after_first)

    # Serie diaria (un valor por jornada) del rendimiento de la primera
    # barra, construida solo con las filas de la primera barra.
    first_bar_dates = pd.Index(df.index.date)[is_first.values]
    r_open_values = np.log(
        df.loc[is_first, "close"].to_numpy() / df.loc[is_first, "open"].to_numpy()
    )
    day_r_open = pd.Series(r_open_values, index=first_bar_dates)
    day_r_open = day_r_open.groupby(level=0).first().sort_index()

    # sd_open de hoy usa solo jornadas YA CERRADAS anteriores (shift(1)),
    # nunca la jornada actual.
    sd_open_day = day_r_open.shift(1).rolling(atr_n, min_periods=atr_n).std()
    z_day = day_r_open / sd_open_day

    day_key = pd.Series(df.index.date, index=df.index)
    sd_open_bar = day_key.map(sd_open_day)
    z_open_bar = day_key.map(z_day)

    sd_open_bar = sd_open_bar.where(after_first)
    z_open_bar = z_open_bar.where(after_first)

    out = pd.DataFrame(index=df.index)
    out["r_open"] = r_open_bar
    out["sd_open"] = sd_open_bar
    out["z_open"] = z_open_bar
    out["first_open_today"] = first_open_ffill
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["is_last_bar"] = is_last.astype(float)
    return out


def generate_signals(df, atr_n, thr_open, hold_max):
    is_first, is_entry_bar, is_last = _session_markers(df)
    ind = indicators(df, atr_n, thr_open, hold_max)

    z_open = ind["z_open"]
    first_open_today = ind["first_open_today"]

    cond_a = (z_open >= thr_open).fillna(False)
    cond_b = (df["close"] > first_open_today).fillna(False)

    entries = (is_entry_bar & cond_a & cond_b)
    entries = entries.fillna(False).astype(bool)

    exits_by_hold = entries.shift(hold_max, fill_value=False).astype(bool)
    exits = (is_last.astype(bool) | exits_by_hold)
    exits = exits.fillna(False).astype(bool)

    return entries, exits