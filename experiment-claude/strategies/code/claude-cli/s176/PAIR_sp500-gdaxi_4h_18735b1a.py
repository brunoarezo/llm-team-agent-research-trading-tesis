import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),     # ventana para media/desviación del diferencial de retornos acumulados
    "ret_n": (4, 60, "int"),       # nº de barras para el retorno acumulado de cada índice
    "z_entry": (1.0, 3.0, "float"),  # umbral de entrada del z-score
    "z_exit": (0.0, 1.5, "float"),   # umbral de reversión para salir
    "hold_max": (10, 100, "int"),    # nº máximo de barras en posición
}


def indicators(df_a, df_b, z_win, ret_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno acumulado de cada instrumento en las últimas ret_n barras (sin lookahead: solo close pasado/actual).
    cum_ret_a = close_a / close_a.shift(ret_n) - 1.0
    cum_ret_b = close_b / close_b.shift(ret_n) - 1.0

    # Diferencial de retornos acumulados: mide el desfase mecánico entre las dos sesiones.
    diff = cum_ret_a - cum_ret_b

    mean = diff.rolling(z_win).mean()
    std = diff.rolling(z_win).std()
    zscore = (diff - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    out["diff"] = diff
    out["diff_mean"] = mean
    out["diff_std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, z_win, ret_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_win, ret_n, z_entry, z_exit, hold_max)
    zscore = ind["zscore"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0   # 0 = flat, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    z_vals = zscore.to_numpy()

    for t in range(n):
        z = z_vals[t]
        if np.isnan(z):
            continue

        if position == 0:
            if z < -z_entry:
                entries_long.iloc[t] = True
                position = 1
                bars_in_pos = 0
            elif z > z_entry:
                entries_short.iloc[t] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(z) <= z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[t] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(z) <= z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[t] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short