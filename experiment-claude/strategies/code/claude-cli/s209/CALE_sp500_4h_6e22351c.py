import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (1, 3, "int"),      # 0=lunes ... 1=martes, 2=miercoles, 3=jueves
    "sma_n": (20, 120, "int"),
    "ret_n": (5, 40, "int"),
    "umbral_ret": (-5.0, 5.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, dia_entrada, sma_n, ret_n, umbral_ret, hold_bars):
    close = df["close"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    ret_pct = (close / close.shift(ret_n) - 1.0) * 100.0

    roll_min = close.rolling(ret_n, min_periods=ret_n).min()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["ret_pct"] = ret_pct
    out["roll_min"] = roll_min
    out["dow"] = dow
    return out


def generate_signals(df, dia_entrada, sma_n, ret_n, umbral_ret, hold_bars):
    close = df["close"]
    n = len(df)

    ind = indicators(df, dia_entrada, sma_n, ret_n, umbral_ret, hold_bars)
    sma = ind["sma"]
    ret_pct = ind["ret_pct"]
    roll_min = ind["roll_min"]
    dow = ind["dow"]

    # Todas las condiciones se evaluan sobre la barra previa (cerrada) a la entrada
    sma_prev = sma.shift(1)
    ret_prev = ret_pct.shift(1)
    roll_min_prev = roll_min.shift(1)
    close_prev = close.shift(1)

    dow_arr = dow.values
    is_first_bar_of_day = np.zeros(n, dtype=bool)
    is_first_bar_of_day[0] = True
    if n > 1:
        is_first_bar_of_day[1:] = dow_arr[1:] != dow_arr[:-1]

    is_target_day = (dow_arr == dia_entrada)

    trend_ok = (close_prev > sma_prev).values
    weak_ok = (ret_prev < umbral_ret).values

    valid = (
        ~sma_prev.isna().values
        & ~ret_prev.isna().values
        & ~roll_min_prev.isna().values
    )

    entries_arr = (
        is_first_bar_of_day
        & is_target_day
        & trend_ok
        & weak_ok
        & valid
    )

    entries = pd.Series(entries_arr, index=df.index)

    # Salidas: hold_bars barras despues de la entrada, o antes si el cierre
    # cae por debajo del minimo de las ret_n barras previas a la entrada.
    exits_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries_arr)
    close_vals = close.values
    roll_min_prev_vals = roll_min_prev.values

    for idx in entry_idx:
        stop_level = roll_min_prev_vals[idx]
        time_exit_idx = idx + hold_bars
        exit_i = None
        max_i = min(time_exit_idx, n - 1)
        for i in range(idx + 1, max_i + 1):
            if not np.isnan(stop_level) and close_vals[i] < stop_level:
                exit_i = i
                break
        if exit_i is None:
            exit_i = time_exit_idx if time_exit_idx <= n - 1 else n - 1
        exits_arr[exit_i] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits