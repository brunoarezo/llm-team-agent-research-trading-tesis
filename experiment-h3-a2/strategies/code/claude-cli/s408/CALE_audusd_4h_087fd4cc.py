import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral": (0.001, 0.02, "float"),
    "pos_max": (0.1, 0.6, "float"),
    "n_semanas": (2, 20, "int"),
    "hold_bars": (1, 15, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).values


def indicators(df, umbral, pos_max, n_semanas, hold_bars):
    idx = df.index
    week_id = _week_id(idx)
    wk = pd.Series(week_id, index=idx, name="week_id")

    # Agregados semanales calculados SOLO con barras de esa misma semana.
    grp = df.groupby(wk)
    week_open = grp["open"].first().sort_index()
    week_close = grp["close"].last().sort_index()
    week_high = grp["high"].max().sort_index()
    week_low = grp["low"].min().sort_index()

    ret_viernes_w = week_close / week_open - 1.0

    # Rango de las n_semanas semanas PREVIAS a la semana en curso (shift(1)
    # excluye la semana actual de su propio rango de referencia).
    roll_high_prev = week_high.shift(1).rolling(n_semanas, min_periods=n_semanas).max()
    roll_low_prev = week_low.shift(1).rolling(n_semanas, min_periods=n_semanas).min()
    rng = roll_high_prev - roll_low_prev
    pos_semana_w = (week_close - roll_low_prev) / rng.replace(0, np.nan)

    # Estas series semanales (indexadas por semana W) solo quedan
    # completamente determinadas al cerrar la última barra de la semana W.
    # Para usarlas sin look-ahead, se desplazan una semana hacia adelante:
    # el valor que "está disponible" durante la semana W+1 es el que
    # terminó de calcularse al cierre de la semana W (ya en el pasado para
    # cualquier barra de W+1, incluida su primera barra).
    ret_viernes_avail = ret_viernes_w.shift(1)
    pos_semana_avail = pos_semana_w.shift(1)
    close_viernes_ref_avail = week_close.shift(1)

    ret_viernes = wk.map(ret_viernes_avail)
    pos_semana = wk.map(pos_semana_avail)
    close_viernes_ref = wk.map(close_viernes_ref_avail)

    out = pd.DataFrame(
        {
            "ret_viernes": ret_viernes.values,
            "pos_semana": pos_semana.values,
            "close_viernes_ref": close_viernes_ref.values,
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral, pos_max, n_semanas, hold_bars):
    ind = indicators(df, umbral, pos_max, n_semanas, hold_bars)

    idx = df.index
    week_id = _week_id(idx)
    wk = pd.Series(week_id, index=idx)
    is_first_bar = wk.ne(wk.shift(1))
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = True

    cond = (ind["ret_viernes"] < -umbral) & (ind["pos_semana"] < pos_max)
    entry_signal = (is_first_bar & cond).values

    close = df["close"].to_numpy()
    ref_close_vals = ind["close_viernes_ref"].to_numpy()

    n = len(idx)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    ref_close = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close[i] > ref_close or bars_in_pos >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                ref_close = np.nan

        if (not in_position) and entry_signal[i] and not np.isnan(ref_close_vals[i]):
            entries_arr[i] = True
            in_position = True
            bars_in_pos = 0
            ref_close = ref_close_vals[i]

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits