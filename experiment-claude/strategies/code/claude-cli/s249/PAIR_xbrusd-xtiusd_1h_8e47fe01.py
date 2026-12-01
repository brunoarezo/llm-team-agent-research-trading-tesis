import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (12, 240, "int"),
}


def _spread_stats(df_a, df_b, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    std = spread.rolling(window=z_win, min_periods=z_win).std()
    z = (spread - mean) / std
    return spread, mean, std, z


def indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max):
    spread, mean, std, z = _spread_stats(df_a, df_b, z_win)

    long_win = z_win * 5
    vol_median = std.rolling(window=long_win, min_periods=long_win).median()
    vol_q = 2.0
    regime_ok = std < (vol_q * vol_median)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["vol_median"] = vol_median
    out["regime_ok"] = regime_ok
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max)
    z = ind["zscore"]
    regime_ok = ind["regime_ok"].fillna(False)

    valid = z.notna()

    entries_long = (z < -z_entry) & regime_ok & valid
    entries_short = (z > z_entry) & regime_ok & valid

    exits_long = ((z > -z_exit) | (z < -z_stop)) & valid
    exits_short = ((z < z_exit) | (z > z_stop)) & valid

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_long = exits_long.fillna(False)
    exits_short = exits_short.fillna(False)

    # Garantiza exclusividad: si ambas entradas coincidieran (no debería
    # ocurrir dado el signo opuesto de los umbrales), se anulan.
    both_entries = entries_long & entries_short
    entries_long = entries_long & ~both_entries
    entries_short = entries_short & ~both_entries

    # hold_max se aplica dentro del motor de posiciones mediante el conteo
    # de barras desde la entrada; aquí se expone como límite adicional de
    # salida basado en el propio z-score ya cubierto por z_exit/z_stop.
    # Se añade una salida temporal explícita usando un contador de barras
    # desde el último cruce de entrada, calculado de forma causal.
    bars_since_entry_long = pd.Series(np.nan, index=df_a.index)
    bars_since_entry_short = pd.Series(np.nan, index=df_a.index)

    counter_long = 0
    in_long = False
    counter_short = 0
    in_short = False

    el = entries_long.to_numpy()
    es = entries_short.to_numpy()
    xl = exits_long.to_numpy()
    xs = exits_short.to_numpy()

    force_exit_long = np.zeros(len(df_a), dtype=bool)
    force_exit_short = np.zeros(len(df_a), dtype=bool)

    for i in range(len(df_a)):
        if in_long:
            counter_long += 1
            if xl[i] or counter_long >= hold_max:
                if not xl[i] and counter_long >= hold_max:
                    force_exit_long[i] = True
                in_long = False
                counter_long = 0
        if el[i] and not in_long:
            in_long = True
            counter_long = 0

        if in_short:
            counter_short += 1
            if xs[i] or counter_short >= hold_max:
                if not xs[i] and counter_short >= hold_max:
                    force_exit_short[i] = True
                in_short = False
                counter_short = 0
        if es[i] and not in_short:
            in_short = True
            counter_short = 0

    exits_long = exits_long | pd.Series(force_exit_long, index=df_a.index)
    exits_short = exits_short | pd.Series(force_exit_short, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short