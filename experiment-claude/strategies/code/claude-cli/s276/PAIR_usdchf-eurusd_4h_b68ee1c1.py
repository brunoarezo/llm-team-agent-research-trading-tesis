import pandas as pd
import numpy as np

# Instrumentos: df_a = usdchf, df_b = eurusd
# s = log(usdchf) + log(eurusd) cancela el USD y deja el EUR/CHF implícito.
# Largo el spread (s barato => euro implícito infravalorado frente al franco)
# Corto el spread (s caro => euro implícito sobrevalorado frente al franco)

PARAM_SPACE = {
    "z_n": (20, 150, "int"),        # ventana de la media/desv. del spread
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada (|z| > z_in)
    "z_exit": (0.0, 1.0, "float"),  # umbral de salida (|z| <= z_exit)
    "hold_max": (5, 60, "int"),     # barras máximas en la posición
}


def indicators(df_a, df_b, z_n, z_in, z_exit, hold_max):
    close_a = df_a["close"]  # usdchf
    close_b = df_b["close"]  # eurusd

    s = np.log(close_a) + np.log(close_b)
    mean = s.rolling(window=z_n, min_periods=z_n).mean()
    std = s.rolling(window=z_n, min_periods=z_n).std()
    z = (s - mean) / std

    out = pd.DataFrame(
        {
            "spread": s,
            "spread_mean": mean,
            "spread_std": std,
            "zscore": z,
        }
    )
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_exit, hold_max)
    z_series = ind["zscore"]
    idx = z_series.index
    n = len(z_series)

    # Se trabaja sobre arrays nuevos (no vistas de otros arrays) para evitar
    # cualquier problema de "read-only" al asignar.
    z_vals = z_series.to_numpy(copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if in_long:
            bars_in_trade += 1
            if zi >= -z_exit or bars_in_trade >= hold_max:
                exits_long[i] = True
                in_long = False
                bars_in_trade = 0
            continue

        if in_short:
            bars_in_trade += 1
            if zi <= z_exit or bars_in_trade >= hold_max:
                exits_short[i] = True
                in_short = False
                bars_in_trade = 0
            continue

        # Sin posición abierta: se evalúan entradas (mutuamente excluyentes,
        # ya que z_in > 0 impide que z < -z_in y z > z_in ocurran a la vez).
        if zi < -z_in:
            entries_long[i] = True
            in_long = True
            bars_in_trade = 0
        elif zi > z_in:
            entries_short[i] = True
            in_short = True
            bars_in_trade = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short