import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_er": (8, 40, "int"),
    "er_min": (0.25, 0.65, "float"),
    "n_slow": (15, 80, "int"),
    "exit_factor": (0.4, 0.8, "float"),
    "hold_max": (20, 200, "int"),
}


def _efficiency_ratio(close, n_er):
    net_change = (close - close.shift(n_er)).abs()
    path = close.diff().abs().rolling(window=n_er, min_periods=n_er).sum()
    er = net_change / path.replace(0, np.nan)
    return er


def indicators(df, n_er, er_min, n_slow, exit_factor, hold_max):
    close = df["close"]

    er = _efficiency_ratio(close, n_er)
    direction_up = close > close.shift(n_er)
    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    above_sma = close > sma_slow
    exit_threshold = er_min * exit_factor

    out = pd.DataFrame(index=df.index)
    out["efficiency_ratio"] = er
    out["direction_up"] = direction_up.astype(float)
    out["sma_slow"] = sma_slow
    out["above_sma"] = above_sma.astype(float)
    out["er_entry_threshold"] = er_min
    out["er_exit_threshold"] = exit_threshold
    return out


def generate_signals(df, n_er, er_min, n_slow, exit_factor, hold_max):
    close = df["close"]

    er = _efficiency_ratio(close, n_er)
    direction_up = close > close.shift(n_er)
    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    above_sma = close > sma_slow
    exit_threshold = er_min * exit_factor

    valid = er.notna() & sma_slow.notna()

    entries = valid & (er >= er_min) & direction_up & above_sma

    er_exit = valid & (er < exit_threshold)
    sma_exit = valid & (~above_sma)

    entries = entries.fillna(False)
    raw_exit = (er_exit | sma_exit).fillna(False)

    # Construir salida por tiempo máximo en posición sin usar información futura:
    # se simula la posición barra a barra siguiendo entradas y salidas por regla,
    # y se fuerza el cierre al llegar a hold_max barras desde la entrada.
    n = len(df)
    entries_arr = entries.to_numpy()
    raw_exit_arr = raw_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            time_exit = bars_in_pos >= hold_max
            if raw_exit_arr[i] or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits