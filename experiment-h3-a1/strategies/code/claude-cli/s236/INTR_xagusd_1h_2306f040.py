import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (2, 12, "int"),
    "ret_thr": (0.5, 3.0, "float"),
    "std_n": (20, 150, "int"),
    "vol_ratio": (0.5, 1.2, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ret_n, ret_thr, std_n, vol_ratio, hold_max):
    close = df["close"]
    volume = df["volume"]

    # retorno acumulado sobre las ret_n barras cerradas previas (no incluye la barra actual)
    ret_close_prev = close.shift(1)
    ret_n_ret = ret_close_prev / ret_close_prev.shift(ret_n) - 1.0

    # desviacion tipica de ese retorno de ret_n barras, medida sobre std_n barras previas (excluye la actual)
    ret_n_std = ret_n_ret.shift(1).rolling(std_n, min_periods=std_n).std()

    # umbral de caida (negativo)
    drop_threshold = -ret_thr * ret_n_std

    # volumen (tics) acumulado en las ultimas ret_n barras cerradas
    vol_sum_prev = volume.shift(1).rolling(ret_n, min_periods=ret_n).sum()

    # media movil del volumen acumulado equivalente sobre std_n barras previas (excluye la actual)
    vol_sum_avg = vol_sum_prev.shift(1).rolling(std_n, min_periods=std_n).mean()

    vol_limit = vol_ratio * vol_sum_avg

    out = pd.DataFrame(index=df.index)
    out["ret_n_ret"] = ret_n_ret
    out["ret_n_std"] = ret_n_std
    out["drop_threshold"] = drop_threshold
    out["vol_sum_prev"] = vol_sum_prev
    out["vol_sum_avg"] = vol_sum_avg
    out["vol_limit"] = vol_limit
    return out


def generate_signals(df, ret_n, ret_thr, std_n, vol_ratio, hold_max):
    close = df["close"]
    ind = indicators(df, ret_n, ret_thr, std_n, vol_ratio, hold_max)

    drop_condition = ind["ret_n_ret"] < ind["drop_threshold"]
    low_tick_activity = ind["vol_sum_prev"] < ind["vol_limit"]

    entries = (drop_condition & low_tick_activity).fillna(False)

    # cierre justo antes del inicio del tramo de caida: cierre de hace ret_n+1 barras
    # (la ultima barra "normal" antes de que empezaran las ret_n barras de caida)
    pre_drop_close = close.shift(1).shift(ret_n)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    pre_drop_vals = pre_drop_close.to_numpy()

    last_exit_bar = -1
    for i in entry_idx:
        if i <= last_exit_bar:
            # ya estamos dentro de una posicion abierta por una entrada previa
            continue
        target = pre_drop_vals[i]
        exit_bar = None
        max_j = min(n - 1, i + hold_max)
        for j in range(i + 1, max_j + 1):
            if not np.isnan(target) and close_vals[j] > target:
                exit_bar = j
                break
        if exit_bar is None:
            exit_bar = max_j
        exits.iloc[exit_bar] = True
        last_exit_bar = exit_bar

    return entries, exits