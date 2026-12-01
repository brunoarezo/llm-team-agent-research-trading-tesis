import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 120, "int"),     # ventana para media y desviacion tipica del spread (z-score)
    "entry_z": (1.0, 3.0, "float"),   # umbral de z-score para abrir posicion
    "exit_z": (0.1, 1.5, "float"),    # umbral de z-score para cerrar posicion
    "hold_max": (6, 60, "int"),       # barras maximas en posicion (4h: 6 barras = 1 dia, 60 = 10 dias)
    "drift_max": (0.5, 3.0, "float"), # deriva maxima permitida de la media larga (en desv. tipicas cortas)
}


def _compute_core(df_a, df_b, lookback, drift_max):
    """Calcula el spread log y todas las series intermedias, sin usar
    ninguna barra posterior a la actual."""
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    # Media y desviacion tipica calculadas EXCLUSIVAMENTE con barras cerradas
    # hasta la anterior: rolling sobre el pasado y luego shift(1).
    mean_lb = spread.rolling(lookback, min_periods=lookback).mean().shift(1)
    std_lb = spread.rolling(lookback, min_periods=lookback).std().shift(1)

    z = (spread - mean_lb) / std_lb

    # Filtro de deriva estructural: media larga del spread (ventana = 3x lookback,
    # relacion fija, no es un parametro libre), tambien rezagada una barra.
    trend_n = lookback * 3
    trend_ma = spread.rolling(trend_n, min_periods=trend_n).mean().shift(1)
    drift = trend_ma - trend_ma.shift(lookback)
    drift_z = drift / std_lb

    allow_entry = drift_z.abs() <= drift_max

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean_lb": mean_lb,
            "std_lb": std_lb,
            "z": z,
            "trend_ma": trend_ma,
            "drift": drift,
            "drift_z": drift_z,
            "allow_entry": allow_entry,
        },
        index=df_a.index,
    )
    return out


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, drift_max):
    return _compute_core(df_a, df_b, lookback, drift_max)


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, drift_max):
    ind = _compute_core(df_a, df_b, lookback, drift_max)
    z_vals = ind["z"].to_numpy()
    allow_vals = ind["allow_entry"].to_numpy()

    n = len(z_vals)
    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue
        ai = bool(allow_vals[i])

        if position == 0:
            if ai and zi < -entry_z:
                long_entries[i] = True
                position = 1
                bars_in_pos = 0
            elif ai and zi > entry_z:
                short_entries[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(zi) < exit_z) or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    long_exits[i] = True
                else:
                    short_exits[i] = True
                position = 0
                bars_in_pos = 0

    idx = ind.index
    return (
        pd.Series(long_entries, index=idx),
        pd.Series(long_exits, index=idx),
        pd.Series(short_entries, index=idx),
        pd.Series(short_exits, index=idx),
    )