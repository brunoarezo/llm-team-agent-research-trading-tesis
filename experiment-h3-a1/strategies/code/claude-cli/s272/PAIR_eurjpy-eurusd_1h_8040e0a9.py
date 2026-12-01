import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _compute_core(df_a, df_b, lookback):
    """Calcula el log-ratio eurjpy/eurusd, su z-score y el percentil causal
    de la desviación típica sobre las últimas 250 barras. Todo se hace con
    ventanas móviles hacia atrás, sin usar información futura."""
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index)

    r = np.log(close_a) - np.log(close_b)
    mean = r.rolling(lookback, min_periods=lookback).mean()
    std = r.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (r - mean) / std

    # Percentil causal de la desviación típica dentro de las 250 barras
    # previas (incluida la actual). Ventana fija, no es un parámetro libre
    # porque solo actúa como filtro de contexto, no cambia entradas/salidas
    # por sí sola de forma independiente de los otros parámetros.
    vol_window = 250
    vol_pctile = std.rolling(vol_window, min_periods=vol_window).apply(
        lambda x: float(np.mean(x <= x[-1])), raw=True
    )

    return r, mean, std, z, vol_pctile


def indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max):
    r, mean, std, z, vol_pctile = _compute_core(df_a, df_b, lookback)
    out = pd.DataFrame(
        {
            "log_ratio": r,
            "media_movil": mean,
            "desv_tipica": std,
            "z_score": z,
            "vol_percentil": vol_pctile,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max)
    z = ind["z_score"]
    pct = ind["vol_percentil"]

    index = z.index
    n = len(index)

    z_vals = z.to_numpy()
    pct_vals = pct.to_numpy()

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        pi = pct_vals[i]
        valid = not (np.isnan(zi) or np.isnan(pi))

        exited_this_bar = False

        if position == 1:
            bars_in_pos += 1
            if valid and (abs(zi) < exit_z or bars_in_pos >= hold_max or zi < -stop_z):
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True
        elif position == -1:
            bars_in_pos += 1
            if valid and (abs(zi) < exit_z or bars_in_pos >= hold_max or zi > stop_z):
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar and valid:
            vol_ok = pi <= 0.80
            if vol_ok and zi < -entry_z:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok and zi > entry_z:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=index)
    exits_long = pd.Series(exits_long_arr, index=index)
    entries_short = pd.Series(entries_short_arr, index=index)
    exits_short = pd.Series(exits_short_arr, index=index)

    return entries_long, exits_long, entries_short, exits_short