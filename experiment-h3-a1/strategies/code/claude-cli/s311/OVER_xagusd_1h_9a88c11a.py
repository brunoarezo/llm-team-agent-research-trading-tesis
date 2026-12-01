import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 20, "int"),          # barras usadas para medir el retorno de cierre de semana
    "entry_hour": (0, 23, "int"),        # hora (hora del índice) que marca el cierre semanal declarado del viernes
    "hold_bars": (1, 24, "int"),         # barras a mantener desde la reapertura semanal
    "ret_threshold": (-2.0, 2.0, "float"),  # umbral de retorno (%) para considerar "debilidad" el viernes
}


def _week_key(index):
    iso = index.isocalendar()
    # clave única por semana ISO (año*100 + semana), solo depende de la propia marca temporal
    return (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).astype(np.int64)


def indicators(df, n_barras, entry_hour, hold_bars, ret_threshold):
    close = df["close"]

    # Retorno de las últimas n_barras barras hasta la barra actual (solo pasado)
    ret_n = close.pct_change(n_barras) * 100.0

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... viernes=4, domingo=6

    week_key = pd.Series(_week_key(df.index), index=df.index)
    prev_week_key = week_key.shift(1)

    # Reapertura: la primera barra observada de una semana distinta a la barra anterior.
    # Solo compara con el pasado (shift(1)), nunca con el futuro.
    is_reopen = (week_key != prev_week_key) & prev_week_key.notna()

    # Contador de barras desde la última reapertura (0 en la propia barra de reapertura)
    group_id = is_reopen.cumsum()
    bars_since_reopen = df.groupby(group_id).cumcount().astype(float)
    bars_since_reopen = pd.Series(bars_since_reopen.values, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["hour"] = hour.astype(float)
    out["dow"] = dow.astype(float)
    out["is_reopen"] = is_reopen.astype(float)
    out["bars_since_reopen"] = bars_since_reopen

    return out


def generate_signals(df, n_barras, entry_hour, hold_bars, ret_threshold):
    ind = indicators(df, n_barras, entry_hour, hold_bars, ret_threshold)

    is_friday = ind["dow"] == 4
    is_entry_hour = ind["hour"] == entry_hour
    is_weak = ind["ret_n"] <= ret_threshold

    entries = (is_friday & is_entry_hour & is_weak).fillna(False)

    exits = (ind["bars_since_reopen"] == hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits