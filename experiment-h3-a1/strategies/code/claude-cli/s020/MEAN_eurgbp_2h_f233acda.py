import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (30, 100, "int"),
    "k_entrada": (1.0, 2.8, "float"),
    "k_stop": (2.5, 4.5, "float"),
    "rechazo_min": (0.1, 0.6, "float"),
    "hold_bars": (15, 70, "int"),
}


def indicators(df, n_ma, k_entrada, k_stop, rechazo_min, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean().shift(1)
    std_ret = log_ret.rolling(window=n_ma, min_periods=n_ma).std().shift(1)
    std_precio = std_ret * close.shift(1)

    banda_entrada = ma - k_entrada * std_precio
    banda_stop = ma - k_stop * std_precio

    rango = (high - low).replace(0, np.nan)
    posicion_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std_precio"] = std_precio
    out["banda_entrada"] = banda_entrada
    out["banda_stop"] = banda_stop
    out["posicion_en_rango"] = posicion_en_rango
    return out


def generate_signals(df, n_ma, k_entrada, k_stop, rechazo_min, hold_bars):
    ind = indicators(df, n_ma, k_entrada, k_stop, rechazo_min, hold_bars)
    close = df["close"]

    cond_extremo = close < ind["banda_entrada"]
    cond_rechazo = ind["posicion_en_rango"] >= rechazo_min

    entries = (cond_extremo & cond_rechazo).fillna(False)

    cond_reversion = close > ind["ma"]
    cond_invalidacion = close < ind["banda_stop"]

    salida_regla = (cond_reversion | cond_invalidacion).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    salida_regla_arr = salida_regla.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if salida_regla_arr[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits