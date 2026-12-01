import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.002, 0.02, "float"),
    "percentil_bajo": (0.10, 0.40, "float"),
    "bars_per_day": (5, 9, "int"),
}


def _session_info(df, bars_per_day):
    n = len(df)
    pos_in_day = np.arange(n) % bars_per_day
    day_id = np.arange(n) // bars_per_day
    is_last_bar = pos_in_day == (bars_per_day - 1)
    is_first_bar = pos_in_day == 0
    return day_id, is_first_bar, is_last_bar


def indicators(df, umbral_ret, percentil_bajo, bars_per_day):
    bars_per_day = int(round(bars_per_day))
    n = len(df)
    day_id, is_first_bar, is_last_bar = _session_info(df, bars_per_day)

    open_arr = df["open"].to_numpy(dtype=float)
    high_arr = df["high"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)

    day_open = np.full(n, np.nan)
    day_high = np.full(n, np.nan)
    day_low = np.full(n, np.nan)

    cur_open = np.nan
    cur_high = -np.inf
    cur_low = np.inf
    cur_day = -1

    for i in range(n):
        d = day_id[i]
        if d != cur_day:
            cur_day = d
            cur_open = open_arr[i]
            cur_high = high_arr[i]
            cur_low = low_arr[i]
        else:
            if high_arr[i] > cur_high:
                cur_high = high_arr[i]
            if low_arr[i] < cur_low:
                cur_low = low_arr[i]
        day_open[i] = cur_open
        day_high[i] = cur_high
        day_low[i] = cur_low

    session_ret = (close_arr - day_open) / day_open
    day_range = day_high - day_low
    range_safe = np.where(day_range == 0, np.nan, day_range)
    close_pct_in_range = (close_arr - day_low) / range_safe

    out = pd.DataFrame(
        {
            "session_ret": session_ret,
            "day_open": day_open,
            "day_high": day_high,
            "day_low": day_low,
            "close_pct_in_range": close_pct_in_range,
            "is_last_bar": is_last_bar.astype(float),
            "is_first_bar": is_first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_ret, percentil_bajo, bars_per_day):
    bars_per_day = int(round(bars_per_day))
    ind = indicators(df, umbral_ret, percentil_bajo, bars_per_day)

    is_last_bar = ind["is_last_bar"].astype(bool)
    is_first_bar = ind["is_first_bar"].astype(bool)

    weak_close = (ind["session_ret"] < -umbral_ret) | (
        ind["close_pct_in_range"] < percentil_bajo
    )

    entries = (is_last_bar & weak_close).fillna(False)

    # Salida: primera barra de la sesion siguiente (open del proximo dia habil)
    # Se dispara cuando hubo una entrada en la barra inmediatamente anterior,
    # usando solo informacion ya materializada (shift hacia adelante, sin -n).
    entries_shifted = entries.shift(1, fill_value=False)
    exits = (is_first_bar & entries_shifted).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits