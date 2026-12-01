import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (30, 260, "int"),
    "z_entry": (1.0, 2.8, "float"),
    "z_exit": (-0.3, 0.7, "float"),
    "z_stop": (2.8, 5.2, "float"),
    "max_hold": (5, 45, "int"),
}

# Filtro fijo de deriva de régimen: la media corta no puede alejarse de la
# media larga (3x la ventana) en más de esta cantidad de desviaciones.
# No es un parámetro libre: su variación no cambia el carácter de la señal
# (es un filtro de seguridad secundario), por lo que se fija para respetar
# el máximo de 5 parámetros del contrato.
_DRIFT_MAX = 1.0


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, max_hold):
    r = _log_ratio(df_a, df_b)
    mean_short = r.rolling(z_window, min_periods=z_window).mean()
    std_short = r.rolling(z_window, min_periods=z_window).std()
    long_window = 3 * z_window
    mean_long = r.rolling(long_window, min_periods=long_window).mean()

    z = (r - mean_short) / std_short
    z_prev = z.shift(1)

    drift = (mean_short - mean_long).abs() / std_short

    out = pd.DataFrame(
        {
            "log_ratio": r,
            "mean_short": mean_short,
            "std_short": std_short,
            "mean_long": mean_long,
            "z": z,
            "z_prev": z_prev,
            "drift_in_std": drift,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, z_stop, max_hold):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, max_hold)
    z = ind["z"]
    z_prev = ind["z_prev"]
    drift = ind["drift_in_std"]

    valid = z.notna() & z_prev.notna() & drift.notna()
    no_regime_shift = drift < _DRIFT_MAX

    # Spread BARATO: z muy negativo pero dejando de ampliarse -> largo spread
    long_entries = valid & no_regime_shift & (z < -z_entry) & (z > z_prev)

    # Spread CARO: z muy positivo pero dejando de ampliarse -> corto spread
    short_entries = valid & no_regime_shift & (z > z_entry) & (z < z_prev)

    # Nunca largo y corto a la vez en la misma barra
    conflict = long_entries & short_entries
    long_entries = long_entries & ~conflict
    short_entries = short_entries & ~conflict

    # Salidas por reversión: z vuelve hacia 0 lo suficiente
    long_exits_reversion = valid & (z > -z_exit)
    short_exits_reversion = valid & (z < z_exit)

    # Salidas por ruptura de la relación (stop)
    long_exits_stop = valid & (z < -z_stop)
    short_exits_stop = valid & (z > z_stop)

    long_exits = long_exits_reversion | long_exits_stop
    short_exits = short_exits_reversion | short_exits_stop

    # Salida por tiempo máximo en posición: se calcula por barras transcurridas
    # desde la última entrada de cada tipo, usando únicamente información pasada.
    n = len(z)
    long_time_exit = pd.Series(False, index=z.index)
    short_time_exit = pd.Series(False, index=z.index)

    bars_since_long_entry = None
    bars_since_short_entry = None
    for i in range(n):
        if long_entries.iloc[i]:
            bars_since_long_entry = 0
        elif bars_since_long_entry is not None:
            bars_since_long_entry += 1
            if bars_since_long_entry >= max_hold:
                long_time_exit.iloc[i] = True
                bars_since_long_entry = None
        if long_exits.iloc[i]:
            bars_since_long_entry = None

        if short_entries.iloc[i]:
            bars_since_short_entry = 0
        elif bars_since_short_entry is not None:
            bars_since_short_entry += 1
            if bars_since_short_entry >= max_hold:
                short_time_exit.iloc[i] = True
                bars_since_short_entry = None
        if short_exits.iloc[i]:
            bars_since_short_entry = None

    long_exits = long_exits | long_time_exit
    short_exits = short_exits | short_time_exit

    # Garantizar exclusividad final entre las cuatro series
    both_long = long_entries & long_exits
    long_entries = long_entries & ~both_long
    both_short = short_entries & short_exits
    short_entries = short_entries & ~both_short

    return (
        long_entries.fillna(False),
        long_exits.fillna(False),
        short_entries.fillna(False),
        short_exits.fillna(False),
    )