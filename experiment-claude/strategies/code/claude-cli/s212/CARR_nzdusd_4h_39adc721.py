import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_long": (80, 260, "int"),
    "pull_n": (6, 30, "int"),
    "shallow_frac": (0.2, 0.6, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, sma_long, pull_n, shallow_frac, hold_max):
    close = df["close"]

    sma = close.rolling(sma_long).mean()

    roll_max = close.rolling(pull_n).max()
    roll_min = close.rolling(pull_n).min()
    range_n = roll_max - roll_min

    # posición relativa del cierre dentro del rango de las últimas pull_n barras
    # 0 = en el mínimo, 1 = en el máximo
    rel_pos = (close - roll_min) / range_n.replace(0, np.nan)

    close_pull_n_ago = close.shift(pull_n)

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma
    out["roll_max_pull_n"] = roll_max
    out["roll_min_pull_n"] = roll_min
    out["rel_pos_in_range"] = rel_pos
    out["close_pull_n_ago"] = close_pull_n_ago
    out["structure_long_intact"] = close > sma
    return out


def generate_signals(df, sma_long, pull_n, shallow_frac, hold_max):
    close = df["close"]

    ind = indicators(df, sma_long, pull_n, shallow_frac, hold_max)
    sma = ind["sma_long"]
    roll_max = ind["roll_max_pull_n"]
    roll_min = ind["roll_min_pull_n"]
    rel_pos = ind["rel_pos_in_range"]
    close_pull_n_ago = ind["close_pull_n_ago"]

    structure_intact = close > sma
    pulled_back = close < close_pull_n_ago
    shallow_pullback = rel_pos <= shallow_frac
    above_pull_low = close > roll_min

    valid = sma.notna() & roll_max.notna() & roll_min.notna() & close_pull_n_ago.notna()

    entries = structure_intact & pulled_back & shallow_pullback & above_pull_low & valid
    entries = entries.fillna(False)

    # Salidas: precio vuelve a tocar el máximo de pull_n barras previo a la entrada,
    # o se rompe la estructura (cierre bajo la media), o expira el tiempo máximo en posición.
    target_exit_level = pd.Series(np.nan, index=df.index)
    bars_in_pos = pd.Series(0, index=df.index, dtype=int)

    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_target = np.nan
    bars_held = 0

    close_vals = close.values
    sma_vals = sma.values
    roll_max_vals = roll_max.values
    entries_vals = entries.values

    exits_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            reached_target = (not np.isnan(entry_target)) and (close_vals[i] >= entry_target)
            structure_broken = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            time_exit = bars_held >= hold_max

            if reached_target or structure_broken or time_exit:
                exits_vals[i] = True
                in_position = False
                entry_target = np.nan
                bars_held = 0
            continue

        if entries_vals[i]:
            in_position = True
            entry_target = roll_max_vals[i]
            bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits