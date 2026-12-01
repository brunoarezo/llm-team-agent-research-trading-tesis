import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (10, 60, "int"),
    "ef_min": (0.25, 0.65, "float"),
    "n_filtro": (10, 80, "int"),
    "ef_exit": (0.10, 0.45, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, n_mom, ef_min, n_filtro, ef_exit, hold_max):
    close = df["close"]

    ret_n = close / close.shift(n_mom) - 1.0

    abs_diff = close.diff().abs()
    camino_n = abs_diff.rolling(window=n_mom, min_periods=n_mom).sum()

    desplazamiento = (close - close.shift(n_mom)).abs()

    ef = desplazamiento / camino_n.replace(0.0, np.nan)

    ma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["camino_n"] = camino_n
    out["ef"] = ef
    out["ma_filtro"] = ma_filtro
    out["close_over_ma"] = close - ma_filtro

    return out


def generate_signals(df, n_mom, ef_min, n_filtro, ef_exit, hold_max):
    ind = indicators(df, n_mom, ef_min, n_filtro, ef_exit, hold_max)

    ret_n = ind["ret_n"]
    ef = ind["ef"]
    close_over_ma = ind["close_over_ma"]

    valid = ret_n.notna() & ef.notna() & close_over_ma.notna()

    entries_raw = valid & (ret_n > 0) & (ef > ef_min) & (close_over_ma > 0)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    ret_vals = ret_n.to_numpy()
    ef_vals = ef.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()
    valid_vals = valid.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            deterioro_ef = valid_vals[i] and (ef_vals[i] < ef_exit)
            momentum_negativo = valid_vals[i] and (ret_vals[i] < 0)
            tiempo_agotado = bars_in_trade >= hold_max

            if deterioro_ef or momentum_negativo or tiempo_agotado:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits