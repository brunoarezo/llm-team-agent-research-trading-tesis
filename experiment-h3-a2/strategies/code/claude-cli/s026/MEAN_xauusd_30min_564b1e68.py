import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 60, "int"),          # ventana para la desviación estándar de retornos
    "k": (1.0, 4.0, "float"),     # múltiplo de sigma que define el desplazamiento anómalo
    "pct_range": (0.05, 0.5, "float"),  # posición máxima del cierre dentro del rango de la barra (decil/percentil inferior)
    "h": (1, 20, "int"),          # barras máximas de tenencia antes de salir por tiempo
}


def indicators(df, n, k, pct_range, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    std = ret.rolling(window=n, min_periods=n).std()
    threshold = -k * std

    bar_range = (high - low)
    safe_range = bar_range.replace(0.0, np.nan)
    range_pos = (close - low) / safe_range
    midpoint = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "return": ret,
            "std": std,
            "threshold": threshold,
            "range": bar_range,
            "range_pos": range_pos,
            "midpoint": midpoint,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, pct_range, h):
    ind = indicators(df, n, k, pct_range, h)

    cond_a = ind["return"] < ind["threshold"]
    cond_b = ind["range_pos"] <= pct_range

    capitulation = (cond_a & cond_b).fillna(False).astype(bool)

    # Entrada en la apertura de la barra siguiente a la barra de capitulación.
    entries_raw = capitulation.shift(1).fillna(False).astype(bool)

    n_rows = len(df)
    close_vals = df["close"].to_numpy()
    midpoint_vals = ind["midpoint"].to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    entries = np.zeros(n_rows, dtype=bool)
    exits = np.zeros(n_rows, dtype=bool)

    in_position = False
    exit_level = np.nan
    bars_held = 0

    for i in range(n_rows):
        if not in_position:
            if entries_raw_vals[i]:
                # La barra de capitulación es la anterior (t = i-1); su punto medio
                # de rango define el nivel de recuperación que cierra la operación.
                trigger_idx = i - 1
                if trigger_idx >= 0 and not np.isnan(midpoint_vals[trigger_idx]):
                    entries[i] = True
                    in_position = True
                    exit_level = midpoint_vals[trigger_idx]
                    bars_held = 0
        else:
            bars_held += 1
            reached_midpoint = (not np.isnan(exit_level)) and (close_vals[i] > exit_level)
            timed_out = bars_held >= h
            if reached_midpoint or timed_out:
                exits[i] = True
                in_position = False
                exit_level = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits