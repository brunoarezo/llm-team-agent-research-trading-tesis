import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "k_shock": (1.0, 3.0, "float"),
    "v_rango": (1.0, 2.5, "float"),
    "n_salida": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_vol, k_shock, v_rango, n_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ret = close / prev_close - 1.0

    ret_std = ret.rolling(window=n_vol, min_periods=n_vol).std()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    tr_mean = true_range.rolling(window=n_vol, min_periods=n_vol).mean()

    sma_salida = close.rolling(window=n_salida, min_periods=n_salida).mean()

    shock_threshold = -k_shock * ret_std
    range_threshold = v_rango * tr_mean

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["true_range"] = true_range
    out["tr_mean"] = tr_mean
    out["sma_salida"] = sma_salida
    out["shock_threshold"] = shock_threshold
    out["range_threshold"] = range_threshold
    return out


def generate_signals(df, n_vol, k_shock, v_rango, n_salida, hold_max):
    ind = indicators(df, n_vol, k_shock, v_rango, n_salida, hold_max)
    close = df["close"]

    valid = ind["ret_std"].notna() & ind["tr_mean"].notna()

    shock_bajista = ind["ret"] < ind["shock_threshold"]
    expansion_rango = ind["true_range"] > ind["range_threshold"]

    entries = valid & shock_bajista & expansion_rango
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.values
    close_arr = close.values
    sma_arr = ind["sma_salida"].values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_val = sma_arr[i]
            exit_by_sma = (not np.isnan(sma_val)) and (close_arr[i] > sma_val)
            exit_by_time = bars_in_trade >= hold_max
            if exit_by_sma or exit_by_time:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits