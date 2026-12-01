import numpy as np
import pandas as pd

PARAM_SPACE = {
    "pre_bars": (1, 4, "int"),
    "entry_hour": (7, 10, "int"),
    "ret_thr": (0.2, 2.0, "float"),
    "std_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def _block_id(index):
    # Un id de bloque por dia de trading (fecha) segun el indice temporal.
    return index.normalize()


def indicators(df, pre_bars, entry_hour, ret_thr, std_n, hold_bars):
    idx = df.index
    hours = idx.hour
    day = _block_id(idx)

    n = len(df)
    close = df["close"].values
    low = df["low"].values

    pre_block_ret = np.full(n, np.nan)
    pre_block_low = np.full(n, np.nan)
    pre_block_std = np.full(n, np.nan)
    is_entry_bar = np.zeros(n, dtype=bool)

    # Para cada dia, localizamos las barras que forman el bloque previo
    # (las 'pre_bars' barras inmediatamente anteriores a la primera barra
    # cuya hora == entry_hour) y las barras de la hora de entrada.
    day_codes = pd.factorize(day)[0]
    unique_days = np.unique(day_codes)

    # Guardamos, por dia, el retorno del bloque previo (cerrado) y su minimo.
    day_pre_ret = {}
    day_pre_low = {}

    for d in unique_days:
        day_mask = day_codes == d
        day_positions = np.where(day_mask)[0]
        day_hours = hours[day_positions]

        entry_positions = day_positions[day_hours == entry_hour]
        if len(entry_positions) == 0:
            continue
        first_entry_pos = entry_positions[0]

        # posicion global donde empieza el bloque previo cerrado
        block_start = first_entry_pos - pre_bars
        block_end = first_entry_pos  # exclusivo, son barras ya cerradas antes de la entrada

        if block_start < 0:
            continue

        # el bloque previo debe pertenecer estrictamente a barras anteriores
        # a la barra de entrada (todas cerradas, ninguna es la barra en curso)
        block_open = close[block_start - 1] if block_start - 1 >= 0 else np.nan
        # retorno del bloque = close al final del bloque / close al inicio del bloque - 1
        if block_start - 1 < 0:
            continue
        c0 = close[block_start - 1]
        c1 = close[block_end - 1]
        if c0 == 0 or np.isnan(c0) or np.isnan(c1):
            continue
        ret = c1 / c0 - 1.0
        block_low_val = np.min(low[block_start:block_end])

        day_pre_ret[d] = ret
        day_pre_low[d] = block_low_val

        # marcamos solo la primera barra de la hora de entrada como candidata
        is_entry_bar[first_entry_pos] = True
        pre_block_ret[first_entry_pos] = ret
        pre_block_low[first_entry_pos] = block_low_val

    # Serie de retornos de bloque solo en las barras de entrada candidatas,
    # usada para calcular la desviacion tipica movil (usando exclusivamente
    # valores ya conocidos hasta ese punto, sin mirar al futuro).
    ret_series_full = pd.Series(pre_block_ret, index=idx)
    ret_known = ret_series_full.copy()
    # desviacion tipica movil sobre las ultimas std_n observaciones de bloque
    # (naturalmente causal: rolling estandar de pandas solo usa pasado+actual)
    rolling_std = ret_known.rolling(window=std_n, min_periods=std_n).std()
    # desplazamos una posicion adicional dentro de las propias observaciones
    # de entrada para no incluir la observacion actual en su propio umbral:
    # usamos el std calculado hasta la barra anterior de la misma serie.
    rolling_std_shifted = rolling_std.shift(1)

    out = pd.DataFrame(index=idx)
    out["pre_block_ret"] = pre_block_ret
    out["pre_block_low"] = pre_block_low
    out["is_entry_hour_bar"] = is_entry_bar
    out["ret_rolling_std"] = rolling_std_shifted.values
    out["ret_threshold"] = out["ret_rolling_std"] * ret_thr
    out["signal_strength"] = out["pre_block_ret"] - out["ret_threshold"]

    return out


def generate_signals(df, pre_bars, entry_hour, ret_thr, std_n, hold_bars):
    ind = indicators(df, pre_bars, entry_hour, ret_thr, std_n, hold_bars)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = (
        ind["is_entry_hour_bar"]
        & ind["pre_block_ret"].notna()
        & ind["ret_rolling_std"].notna()
        & (ind["pre_block_ret"] > ind["ret_threshold"])
        & (ind["pre_block_ret"] > 0)
    )

    entry_positions = np.where(valid.values)[0]
    low_vals = ind["pre_block_low"].values
    close_vals = df["close"].values

    in_position = False
    position_end = -1
    stop_low = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for pos in range(n):
        if in_position:
            # comprobar salida anticipada por rotura del minimo del bloque señal
            if close_vals[pos] < stop_low:
                exits_arr[pos] = True
                in_position = False
                continue
            if pos >= position_end:
                exits_arr[pos] = True
                in_position = False
                continue

        if not in_position and valid.values[pos]:
            entries_arr[pos] = True
            in_position = True
            stop_low = low_vals[pos]
            position_end = pos + hold_bars

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits