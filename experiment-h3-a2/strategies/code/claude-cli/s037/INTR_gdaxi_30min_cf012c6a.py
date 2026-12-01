import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_morning": (4, 10, "int"),      # nº de barras de 30min que forman la ventana matinal (2h-5h)
    "pct_rango": (0.2, 0.6, "float"), # percentil de rango matinal considerado "estrecho"
    "n_lb": (10, 60, "int"),          # nº de días de histórico para calcular el percentil de rango
    "ret_max": (0.001, 0.01, "float"),# umbral máximo de arrastre (retorno acumulado matinal)
    "hold_bars": (2, 12, "int"),      # barras que se mantiene la posición tras la entrada
}


def indicators(df, n_morning, pct_rango, n_lb, ret_max, hold_bars):
    idx = df.index
    day = idx.normalize()

    # posición de cada barra dentro de su sesión (0-based), asumiendo df ordenado cronológicamente
    bar_pos = df.groupby(day).cumcount()

    # apertura del día (primera barra de la sesión)
    day_open = df.groupby(day)["open"].transform("first")

    # rango y retorno acumulados dentro del día usando solo barras ya cerradas
    run_high = df.groupby(day)["high"].cummax()
    run_low = df.groupby(day)["low"].cummin()
    run_range = run_high - run_low
    run_ret = df["close"] / day_open - 1.0

    # barra en la que se cierra la ventana matinal (bar_pos == n_morning - 1)
    is_morning_close = bar_pos == (n_morning - 1)

    # rango/retorno "de la mañana" leídos en el cierre de la ventana y propagados
    # hacia adelante dentro del mismo día (ffill), para que la barra de entrada
    # (justo después) pueda consultarlos sin usar información futura
    morning_range = run_range.where(is_morning_close).groupby(day).ffill()
    morning_ret = run_ret.where(is_morning_close).groupby(day).ffill()

    # serie diaria (un valor por día) con el rango matinal de ese día
    daily_range = run_range.where(is_morning_close).groupby(day).first()

    # percentil histórico del rango matinal calculado SOLO con días previos
    # (shift(1) evita usar el propio día en su umbral)
    daily_thresh = (
        daily_range.rolling(n_lb, min_periods=max(5, n_lb // 3))
        .quantile(pct_rango)
        .shift(1)
    )
    range_threshold = pd.Series(daily_thresh.reindex(day).to_numpy(), index=idx)

    out = pd.DataFrame(index=idx)
    out["bar_pos"] = bar_pos
    out["morning_range"] = morning_range
    out["morning_ret"] = morning_ret
    out["range_threshold"] = range_threshold
    return out


def generate_signals(df, n_morning, pct_rango, n_lb, ret_max, hold_bars):
    idx = df.index
    n = len(idx)
    day = idx.normalize()

    bar_pos = df.groupby(day).cumcount()
    ind = indicators(df, n_morning, pct_rango, n_lb, ret_max, hold_bars)

    is_entry_bar = (bar_pos == n_morning).to_numpy()
    narrow_range = (ind["morning_range"] < ind["range_threshold"]).to_numpy()
    small_drift = ((ind["morning_ret"] > 0.0) & (ind["morning_ret"] < ret_max)).to_numpy()

    entries_arr = is_entry_bar & narrow_range & small_drift

    # última barra de cada sesión (día)
    day_size = df.groupby(day)["close"].transform("size").to_numpy()
    bar_pos_arr = bar_pos.to_numpy()
    last_bar_of_day = bar_pos_arr == (day_size - 1)
    last_pos_array = np.flatnonzero(last_bar_of_day)

    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries_arr)
    if len(entry_positions) > 0 and len(last_pos_array) > 0:
        sidx = np.searchsorted(last_pos_array, entry_positions)
        sidx = np.clip(sidx, 0, len(last_pos_array) - 1)
        last_pos_for_entry = last_pos_array[sidx]

        target = entry_positions + hold_bars
        exit_pos = np.minimum(target, last_pos_for_entry)
        exit_pos = np.minimum(exit_pos, n - 1)
        exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits