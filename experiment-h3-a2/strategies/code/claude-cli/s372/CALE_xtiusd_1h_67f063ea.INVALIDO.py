import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_semana": (1.0, 8.0, "float"),
    "hold_barras": (1, 6, "int"),
}


def _week_id(df):
    idx = df.index
    iso = idx.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, umbral_semana, hold_barras):
    dow = df.index.dayofweek
    week_id = _week_id(df)

    close = df["close"]

    is_friday = pd.Series(dow == 4, index=df.index)
    week_change = week_id != week_id.shift(1)
    # última barra del viernes: es viernes y la barra siguiente cambia de semana
    next_week_changes = week_change.shift(-1).fillna(False)
    last_friday_bar = is_friday & next_week_changes

    # primer cierre de la semana (primera barra de cada semana)
    first_bar_of_week = week_change.astype(bool)
    first_close_of_week = close.where(first_bar_of_week).ffill()

    # cierre de la semana previa conocido en la barra anterior a la actual:
    # retorno semanal = (cierre previo a la barra actual) / (primer cierre conocido de la semana actual) - 1
    prev_close = close.shift(1)
    week_return_pct = (prev_close / first_close_of_week - 1.0) * 100.0

    out = pd.DataFrame(index=df.index)
    out["last_friday_bar"] = last_friday_bar.astype(float)
    out["week_return_pct"] = week_return_pct
    out["first_close_of_week"] = first_close_of_week
    out["week_id"] = week_id.astype(float)
    return out


def generate_signals(df, umbral_semana, hold_barras):
    ind = indicators(df, umbral_semana, hold_barras)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    last_friday_bar = ind["last_friday_bar"].astype(bool)
    week_return_pct = ind["week_return_pct"]

    condition_ok = week_return_pct > -umbral_semana
    entry_signal = last_friday_bar & condition_ok

    entries = entries | entry_signal

    entry_positions = np.flatnonzero(entry_signal.to_numpy())
    exit_positions = entry_positions + hold_barras
    exit_positions = exit_positions[exit_positions < n]

    exits_arr = np.zeros(n, dtype=bool)
    exits_arr[exit_positions] = True
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits