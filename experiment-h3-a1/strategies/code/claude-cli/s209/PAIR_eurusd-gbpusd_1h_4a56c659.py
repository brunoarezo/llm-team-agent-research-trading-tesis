import pandas as pd
import numpy as np

# --- Parámetros libres ---------------------------------------------------
PARAM_SPACE = {
    "lookback": (24, 168, "int"),     # ventana para spread medio/desviación y régimen de volatilidad
    "entry_z": (1.0, 3.0, "float"),   # umbral de z-score para abrir el spread
    "exit_z": (0.0, 1.5, "float"),    # umbral de z-score (banda cerca de cero) para cerrar por reversión
    "hold_max": (5, 120, "int"),      # máximo de barras en posición antes de cerrar por tiempo
    "stop_z": (2.5, 6.0, "float"),    # |z| por encima del cual se asume ruptura de régimen y se corta
}

# --- Constantes fijas del filtro de régimen y de sesión (no son libres:
#     cambiarlas altera el nivel de las señales pero no son parámetros a
#     optimizar dentro del contrato de 5 parámetros máximo) -----------------
_REGIME_MULT = 5      # tamaño de la ventana de régimen = lookback * _REGIME_MULT
_VOL_FLOOR = 0.5       # la vol actual del spread no puede caer por debajo de este múltiplo de su mediana
_VOL_CAP = 2.0         # ni superarlo, para evitar operar en rupturas estructurales
_SESSION_START_HOUR = 12  # UTC, solape Londres-Nueva York
_SESSION_END_HOUR = 16    # UTC


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, stop_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - mean) / std

    regime_n = int(lookback * _REGIME_MULT)
    vol_median = std.rolling(regime_n, min_periods=lookback).median()
    vol_ratio = std / vol_median
    regime_ok = (vol_ratio >= _VOL_FLOOR) & (vol_ratio <= _VOL_CAP)

    hours = df_a.index.hour
    in_session = pd.Series(
        (hours >= _SESSION_START_HOUR) & (hours < _SESSION_END_HOUR),
        index=df_a.index,
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    out["regime_ok"] = regime_ok.fillna(False)
    out["in_session"] = in_session
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, stop_z):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, stop_z)

    z = ind["z"].to_numpy()
    regime_ok = ind["regime_ok"].to_numpy()
    in_session = ind["in_session"].to_numpy()
    n = len(z)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        # --- gestión de salidas de la posición abierta (solo usa datos hasta la barra i) ---
        if position == 1:
            bars_held += 1
            if zi >= -exit_z or zi <= -stop_z or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if zi <= exit_z or zi >= stop_z or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0

        # --- posibles entradas, solo si quedó plano tras la gestión de salidas ---
        if position == 0:
            valid = bool(regime_ok[i]) and bool(in_session[i])
            if valid and zi <= -entry_z:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif valid and zi >= entry_z:
                entries_short[i] = True
                position = -1
                bars_held = 0

    idx = ind.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )