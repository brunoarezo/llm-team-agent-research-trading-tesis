import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_vol": (40, 200, "int"),
    "n_barras": (2, 8, "int"),
    "umbral_k": (0.8, 3.0, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, ventana_vol, n_barras, umbral_k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(ventana_vol).std()

    ret_acum = np.log(close / close.shift(n_barras))
    denom = sigma * math.sqrt(n_barras)
    k = ret_acum / denom

    midpoint = (high + low) / 2.0
    absorcion = close - midpoint

    max_cierre_prev = close.shift(1).rolling(n_barras).max()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["ret_acum"] = ret_acum
    out["k"] = k
    out["midpoint"] = midpoint
    out["absorcion"] = absorcion
    out["max_cierre_prev"] = max_cierre_prev
    return out


def generate_signals(df, ventana_vol, n_barras, umbral_k, hold_bars):
    ind = indicators(df, ventana_vol, n_barras, umbral_k, hold_bars)
    close = df["close"]

    caida_grande = ind["k"] < -umbral_k
    absorbido = ind["absorcion"] > 0

    entries_raw = caida_grande & absorbido
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target_max = np.nan

    entries_arr = entries_raw.values
    close_arr = close.values
    max_cierre_prev_arr = ind["max_cierre_prev"].values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0
                target_max = max_cierre_prev_arr[i]
                entries_out[i] = True
        else:
            bars_in_trade += 1
            reached_target = (not np.isnan(target_max)) and (close_arr[i] >= target_max)
            time_exit = bars_in_trade >= hold_bars
            if reached_target or time_exit:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0
                target_max = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits