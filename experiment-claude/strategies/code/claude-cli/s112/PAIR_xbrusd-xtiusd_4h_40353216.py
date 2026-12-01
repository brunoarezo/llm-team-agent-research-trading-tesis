import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread Brent-WTI (log-spread) en 4h con ventana de anclaje larga
#
#   s   = log(close_xbrusd) - log(close_xtiusd)
#   z   = (s - media_movil(s, lookback)) / desviacion_movil(s, lookback)
#
#   Spread "largo" (barato)  -> comprar xbrusd, vender xtiusd  -> z < -entry_z
#   Spread "corto" (caro)    -> vender xbrusd, comprar xtiusd  -> z >  entry_z
#
#   Filtro: solo se opera si la desviación móvil actual de s supera la
#   mediana de esa misma desviación en las últimas disp_filter_window barras
#   (evita operar dislocaciones microscópicas que el doble spread se come).
#
#   Salida: |z| < exit_z (reversión completada) o hold_max barras en
#   posición, lo que ocurra primero.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "lookback": (60, 250, "int"),           # ventana larga de anclaje del z-score
    "entry_z": (1.0, 3.0, "float"),         # umbral de dislocación para entrar
    "exit_z": (0.1, 1.2, "float"),          # umbral de reversión para salir
    "hold_max": (20, 180, "int"),           # barras máximas en posición (holgura)
    "disp_filter_window": (100, 300, "int"),  # ventana para la mediana de la dispersión
}


def _log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)
    s = np.log(close_a) - np.log(close_b)
    s.name = "spread"
    return s


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, disp_filter_window):
    s = _log_spread(df_a, df_b)

    mean_s = s.rolling(window=lookback, min_periods=lookback).mean()
    std_s = s.rolling(window=lookback, min_periods=lookback).std()

    z = (s - mean_s) / std_s
    z = z.replace([np.inf, -np.inf], np.nan)

    median_disp = std_s.rolling(
        window=disp_filter_window, min_periods=disp_filter_window
    ).median()
    filter_pass = std_s > median_disp

    out = pd.DataFrame(
        {
            "spread": s,
            "mean_spread": mean_s,
            "std_spread": std_s,
            "zscore": z,
            "median_disp": median_disp,
            "filter_pass": filter_pass.astype(bool),
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, disp_filter_window):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, disp_filter_window)

    idx = ind.index
    z_vals = ind["zscore"].to_numpy()
    filt_vals = ind["filter_pass"].to_numpy()
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filt_vals[i]

        if np.isnan(zi):
            continue

        if in_long:
            bars_held += 1
            if abs(zi) < exit_z or bars_held >= hold_max:
                exits_long[i] = True
                in_long = False
                bars_held = 0
        elif in_short:
            bars_held += 1
            if abs(zi) < exit_z or bars_held >= hold_max:
                exits_short[i] = True
                in_short = False
                bars_held = 0
        else:
            if fi and zi < -entry_z:
                entries_long[i] = True
                in_long = True
                bars_held = 0
            elif fi and zi > entry_z:
                entries_short[i] = True
                in_short = True
                bars_held = 0

    entries_long = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short