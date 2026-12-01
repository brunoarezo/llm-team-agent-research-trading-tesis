import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini_eu": (5, 11, "int"),
    "len_eu": (3, 8, "int"),
    "umbral_ret": (0.0015, 0.02, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hora_ini_eu, len_eu, umbral_ret, hold_bars):
    idx = df.index
    hours = idx.hour

    hora_fin_eu = (hora_ini_eu + len_eu) % 24

    is_eu_start = (hours == hora_ini_eu)

    open_arr = df["open"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)
    n = len(df)

    eu_block_ret = np.full(n, np.nan)
    eu_block_closed_at = np.zeros(n, dtype=bool)

    start_idx = -1
    for i in range(n):
        if is_eu_start[i]:
            start_idx = i
        if start_idx >= 0 and (i - start_idx + 1) == len_eu:
            end_idx = i
            o = open_arr[start_idx]
            c = close_arr[end_idx]
            if o != 0 and not math.isnan(o):
                ret = c / o - 1.0
            else:
                ret = np.nan
            eu_block_ret[end_idx] = ret
            eu_block_closed_at[end_idx] = True
            start_idx = -1

    out = pd.DataFrame(index=idx)
    out["eu_block_ret"] = eu_block_ret
    out["eu_block_closed"] = eu_block_closed_at
    out["hora_fin_eu"] = hora_fin_eu
    return out


def generate_signals(df, hora_ini_eu, len_eu, umbral_ret, hold_bars):
    ind = indicators(df, hora_ini_eu, len_eu, umbral_ret, hold_bars)

    n = len(df)
    eu_block_ret = ind["eu_block_ret"].to_numpy()
    eu_block_closed = ind["eu_block_closed"].to_numpy()

    open_arr = df["open"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)

    # Entrada en la barra inmediatamente posterior al cierre de la franja europea,
    # solo si esa franja (ya cerrada) tuvo retorno negativo mas alla del umbral.
    for i in range(n - 1):
        if eu_block_closed[i] and not math.isnan(eu_block_ret[i]):
            if eu_block_ret[i] < -umbral_ret:
                entries[i + 1] = True

    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            ret_since_entry = (close_arr[i] / entry_price - 1.0) if entry_price != 0 else np.nan
            take_profit = (not math.isnan(ret_since_entry)) and (ret_since_entry > 2.0 * umbral_ret)
            time_stop = bars_in_pos >= hold_bars
            if take_profit or time_stop:
                exits[i] = True
                in_pos = False
                entry_price = np.nan
                bars_in_pos = 0

        if entries[i] and not in_pos:
            in_pos = True
            entry_price = open_arr[i]
            bars_in_pos = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s