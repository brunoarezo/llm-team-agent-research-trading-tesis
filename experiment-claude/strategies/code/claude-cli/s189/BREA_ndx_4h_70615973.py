import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N_vol": (5, 30, "int"),
    "pct_vol": (0.05, 0.5, "float"),
    "N_break": (10, 80, "int"),
    "N_exit": (5, 60, "int"),
    "hold_max": (10, 120, "int"),
}

# Ventana fija (no es parámetro libre) para medir el percentil histórico
# de la volatilidad realizada. Debe ser mucho mayor que N_vol.
_M_VOL_WINDOW = 300


def _pct_rank_last(window):
    """Fracción de valores del array que son <= al último valor (causal:
    el array es la ventana [t-M+1 .. t], nunca incluye datos futuros)."""
    last = window[-1]
    if np.isnan(last):
        return np.nan
    valid = window[~np.isnan(window)]
    if valid.size == 0:
        return np.nan
    return float((valid <= last).mean())


def indicators(df, N_vol, pct_vol, N_break, N_exit, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada de las últimas N_vol barras.
    realized_vol = log_ret.rolling(window=N_vol, min_periods=N_vol).std()

    # Percentil de la volatilidad actual dentro de su propia distribución
    # en las últimas _M_VOL_WINDOW barras (sin mirar al futuro).
    vol_pct_rank = realized_vol.rolling(
        window=_M_VOL_WINDOW, min_periods=_M_VOL_WINDOW
    ).apply(_pct_rank_last, raw=True)

    # Nivel de ruptura: máximo de los N_break máximos anteriores,
    # excluida la barra actual.
    breakout_level = close.rolling(window=N_break, min_periods=N_break).max().shift(1)

    # Nivel de salida: mínimo de los N_exit mínimos anteriores,
    # excluida la barra actual.
    exit_level = close.rolling(window=N_exit, min_periods=N_exit).min().shift(1)

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "realized_vol": realized_vol,
            "vol_pct_rank": vol_pct_rank,
            "breakout_level": breakout_level,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N_vol, pct_vol, N_break, N_exit, hold_max):
    ind = indicators(df, N_vol, pct_vol, N_break, N_exit, hold_max)

    close = df["close"]

    compression = ind["vol_pct_rank"] <= pct_vol
    breakout = close > ind["breakout_level"]
    below_exit = close < ind["exit_level"]

    compression = compression.fillna(False).to_numpy(dtype=bool)
    breakout = breakout.fillna(False).to_numpy(dtype=bool)
    below_exit = below_exit.fillna(False).to_numpy(dtype=bool)

    entry_cond = compression & breakout

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if below_exit[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits