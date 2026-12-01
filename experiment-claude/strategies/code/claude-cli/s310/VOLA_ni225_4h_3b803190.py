import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_exp": (1.3, 3.0, "float"),
    "close_pos": (0.2, 0.5, "float"),
    "n_ma": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_atr, k_exp, close_pos, n_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_medio = rango.rolling(window=n_atr, min_periods=n_atr).mean()

    denom = rango.replace(0, np.nan)
    posicion_cierre = (close - low) / denom

    ma_close = close.rolling(window=n_ma, min_periods=n_ma).mean()

    expansion = (rango > k_exp * rango_medio) & (posicion_cierre <= close_pos)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["posicion_cierre"] = posicion_cierre
    out["ma_close"] = ma_close
    out["expansion"] = expansion.astype(float)
    return out


def generate_signals(df, n_atr, k_exp, close_pos, n_ma, hold_max):
    ind = indicators(df, n_atr, k_exp, close_pos, n_ma, hold_max)
    n = len(df)

    low = df["low"]
    close = df["close"]

    expansion = ind["expansion"].fillna(0).astype(bool)
    ma_close = ind["ma_close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    exp_low = np.full(n, np.nan)
    low_arr = low.to_numpy()
    exp_arr = expansion.to_numpy()

    for i in range(n):
        if exp_arr[i]:
            exp_low[i] = low_arr[i]

    # candidato de entrada: barra siguiente a una barra de expansion
    # cuya minima no perfore el minimo de la barra de expansion
    entries_arr = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if exp_arr[i - 1]:
            ref_low = exp_low[i - 1]
            if not np.isnan(ref_low) and low_arr[i] >= ref_low:
                entries_arr[i] = True

    entries = pd.Series(entries_arr, index=df.index)

    # salida: close por encima de la media movil, o hold_max barras tras entrada
    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_pos = 0

    close_arr = close.to_numpy()
    ma_arr = ma_close.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            cond_ma = (not np.isnan(ma_arr[i])) and (close_arr[i] > ma_arr[i])
            cond_hold = bars_in_pos >= hold_max
            if cond_ma or cond_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

        if entries_arr[i] and not in_position:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits