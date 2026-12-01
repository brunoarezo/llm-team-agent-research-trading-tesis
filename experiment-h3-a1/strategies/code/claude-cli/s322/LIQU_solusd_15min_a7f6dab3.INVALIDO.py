import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "mult_tics": (1.0, 5.0, "float"),
    "hold_max": (3, 30, "int"),
    "range_thresh": (0.45, 0.70, "float"),
}


def indicators(df, n_vol, k_sigma, mult_tics, hold_max, range_thresh):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_ret = close / open_ - 1.0

    # Estadisticos de referencia calculados SOLO con las n_vol barras
    # anteriores a la barra de señal (shift(1) antes del rolling evita
    # que la propia barra de señal contamine su propio umbral).
    ret_std_ref = bar_ret.shift(1).rolling(n_vol, min_periods=n_vol).std()
    vol_median_ref = volume.shift(1).rolling(n_vol, min_periods=n_vol).median()

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    threshold_ret = -k_sigma * ret_std_ref
    threshold_vol = mult_tics * vol_median_ref

    out = pd.DataFrame(
        {
            "bar_ret": bar_ret,
            "ret_std_ref": ret_std_ref,
            "threshold_ret": threshold_ret,
            "volume": volume,
            "vol_median_ref": vol_median_ref,
            "threshold_vol": threshold_vol,
            "close_pos_in_range": close_pos_in_range,
            "bar_high": high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_vol, k_sigma, mult_tics, hold_max, range_thresh):
    ind = indicators(df, n_vol, k_sigma, mult_tics, hold_max, range_thresh)

    cond_ret = ind["bar_ret"] < ind["threshold_ret"]
    cond_vol = ind["volume"] > ind["threshold_vol"]
    cond_bounce = ind["close_pos_in_range"] > range_thresh

    entries_raw = (cond_ret & cond_vol & cond_bounce).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    high_arr = ind["bar_high"].to_numpy()
    entries_arr = entries_raw.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if entries_arr[i]:
            entries[i] = True
            entry_high = high_arr[i]
            exit_idx = None
            limit = min(n - 1, i + hold_max)
            for j in range(i + 1, limit + 1):
                if close_arr[j] > entry_high:
                    exit_idx = j
                    break
            if exit_idx is None:
                exit_idx = limit
            exits[exit_idx] = True
            # Evitar solapar una nueva entrada mientras la posición sigue abierta:
            # reanudar la búsqueda de señales justo después de la salida.
            i = exit_idx + 1
        else:
            i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits