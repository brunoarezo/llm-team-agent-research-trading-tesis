import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (2, 12, "int"),          # nº de barras de 30min que forman el tramo de apertura
    "umbral_debilidad": (0.1, 1.5, "float"),  # % de caída mínima vs cierre de sesión anterior para considerar "arranque débil"
    "hold_barras": (2, 16, "int"),        # nº de barras de 30min que se mantiene la posición (acotado a la sesión)
}


def _session_structures(df):
    """Estructuras auxiliares comunes a indicators() y generate_signals()."""
    day_keys = df.index.normalize()

    n = len(df)
    pos_series = pd.Series(np.arange(n), index=df.index)

    bar_pos = pos_series.groupby(day_keys).cumcount()
    day_size = pos_series.groupby(day_keys).transform("size")
    last_bar_pos_of_day = day_size - 1

    day_close = df["close"].groupby(day_keys).last()
    prev_day_close = day_close.shift(1)
    prev_close = pd.Series(day_keys, index=df.index).map(prev_day_close)

    weekday = pd.Series(df.index.weekday, index=df.index)

    cum_return = (df["close"] - prev_close) / prev_close * 100.0

    return day_keys, bar_pos, last_bar_pos_of_day, prev_close, weekday, cum_return


def indicators(df, n_barras, umbral_debilidad, hold_barras):
    day_keys, bar_pos, last_bar_pos_of_day, prev_close, weekday, cum_return = _session_structures(df)

    out = pd.DataFrame(index=df.index)
    out["prev_session_close"] = prev_close
    out["cum_return_from_prev_close_pct"] = cum_return
    out["bar_pos_in_day"] = bar_pos
    out["last_bar_pos_of_day"] = last_bar_pos_of_day
    out["weekday"] = weekday
    out["is_opening_window"] = (bar_pos < n_barras).astype(int)
    out["is_target_weekday"] = weekday.isin([2, 3]).astype(int)  # miércoles=2, jueves=3
    return out


def generate_signals(df, n_barras, umbral_debilidad, hold_barras):
    day_keys, bar_pos, last_bar_pos_of_day, prev_close, weekday, cum_return = _session_structures(df)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if n == 0:
        return entries, exits

    is_target_day = weekday.isin([2, 3])
    in_opening_window = bar_pos < n_barras
    is_weak = cum_return < (-umbral_debilidad)
    has_prev_close = prev_close.notna()

    candidate = (is_target_day & in_opening_window & is_weak & has_prev_close).fillna(False)

    # solo una entrada por día: nos quedamos con la primera barra candidata de cada día
    candidate_int = candidate.astype(int)
    first_occurrence = candidate_int.groupby(day_keys).cumsum() == 1
    entry_mask = candidate & first_occurrence

    entries = entry_mask.copy()

    close_vals = df["close"].values
    prev_close_vals = prev_close.values
    bar_pos_vals = bar_pos.values
    last_bar_pos_vals = last_bar_pos_of_day.values

    entry_positions = np.flatnonzero(entry_mask.values)
    exits_arr = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        bars_left_in_session = int(last_bar_pos_vals[pos] - bar_pos_vals[pos])
        max_hold = min(int(hold_barras), bars_left_in_session)

        if max_hold <= 0:
            # no quedan barras en la sesión para mantener la posición: salir en la propia barra siguiente disponible
            exit_pos = pos
            exits_arr[exit_pos] = True
            continue

        exit_pos = pos + max_hold
        ref_prev_close = prev_close_vals[pos]

        # salida anticipada si el precio recupera el cierre de la sesión anterior
        for j in range(pos + 1, pos + max_hold + 1):
            if not np.isnan(ref_prev_close) and close_vals[j] > ref_prev_close:
                exit_pos = j
                break

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits