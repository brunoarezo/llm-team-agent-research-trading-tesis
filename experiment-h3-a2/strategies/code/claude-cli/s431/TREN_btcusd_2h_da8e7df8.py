import pandas as pd
import numpy as np

PARAM_SPACE = {
    "er_window": (12, 96, "int"),
    "er_entry": (0.2, 0.7, "float"),
    "er_exit": (0.08, 0.35, "float"),
    "max_hold": (36, 360, "int"),
}


def indicators(df, er_window, er_entry, er_exit, max_hold):
    close = df["close"]

    # Numerador: desplazamiento neto en n barras (usa solo datos hasta t)
    net_change = (close - close.shift(er_window)).abs()

    # Denominador: suma de los desplazamientos absolutos barra a barra
    # dentro de la ventana (t-n, t], sin usar informacion futura
    bar_change = close.diff().abs()
    path_sum = bar_change.rolling(window=er_window, min_periods=er_window).sum()

    efficiency_ratio = net_change / path_sum.replace(0.0, np.nan)
    efficiency_ratio = efficiency_ratio.clip(upper=1.0)

    direction_up = close > close.shift(er_window)

    out = pd.DataFrame(index=df.index)
    out["efficiency_ratio"] = efficiency_ratio
    out["net_change"] = net_change
    out["path_sum"] = path_sum
    out["direction_up"] = direction_up.astype(float)
    return out


def generate_signals(df, er_window, er_entry, er_exit, max_hold):
    close = df["close"]
    ind = indicators(df, er_window, er_entry, er_exit, max_hold)

    er = ind["efficiency_ratio"]
    direction_up = close > close.shift(er_window)
    direction_down = close < close.shift(er_window)

    entry_cond = (er > er_entry) & direction_up
    exit_cond_signal = (er < er_exit) | direction_down

    entry_cond = entry_cond.fillna(False)
    exit_cond_signal = exit_cond_signal.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    entry_arr = entry_cond.to_numpy()
    exit_sig_arr = exit_cond_signal.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_sig_arr[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits