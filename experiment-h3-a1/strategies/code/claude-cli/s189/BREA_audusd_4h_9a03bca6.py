import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N_break": (8, 40, "int"),
    "N_eff": (5, 30, "int"),
    "eff_min": (0.1, 0.7, "float"),
    "N_exit": (5, 30, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, N_break, N_eff, eff_min, N_exit, hold_max):
    close = df["close"]

    # Máximo de las N_break barras cerradas previas (excluye la barra actual)
    roll_max_break = close.shift(1).rolling(window=N_break, min_periods=N_break).max()

    # Mínimo de las N_exit barras cerradas previas (excluye la barra actual)
    roll_min_exit = close.shift(1).rolling(window=N_exit, min_periods=N_exit).min()

    # Eficiencia del recorrido sobre las últimas N_eff barras:
    # desplazamiento neto / suma de recorridos absolutos barra a barra
    diffs_abs = close.diff().abs()
    path_sum = diffs_abs.rolling(window=N_eff, min_periods=N_eff).sum()
    net_disp = (close - close.shift(N_eff)).abs()
    efficiency = net_disp / path_sum
    efficiency = efficiency.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "roll_max_break": roll_max_break,
            "roll_min_exit": roll_min_exit,
            "net_disp": net_disp,
            "path_sum": path_sum,
            "efficiency": efficiency,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N_break, N_eff, eff_min, N_exit, hold_max):
    ind = indicators(df, N_break, N_eff, eff_min, N_exit, hold_max)
    close = df["close"]

    breakout = (close > ind["roll_max_break"]).fillna(False)
    eff_ok = (ind["efficiency"] > eff_min).fillna(False)
    entry_signal = (breakout & eff_ok).fillna(False)

    breakdown = (close < ind["roll_min_exit"]).fillna(False)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_vals = entry_signal.values
    breakdown_vals = breakdown.values

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if breakdown_vals[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits