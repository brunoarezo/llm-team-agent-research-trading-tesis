import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 2, "int"),    # dia de la semana de entrada, 0=lunes .. 2=miercoles
    "hora_entrada": (0, 12, "int"),  # hora minima (0-23) de la barra de entrada dentro del dia
    "dia_salida": (1, 4, "int"),     # dia de la semana de salida, 1=martes .. 4=viernes
    "hora_salida": (0, 12, "int"),   # hora minima (0-23) de la barra de salida dentro del dia
    "n_tend": (5, 60, "int"),        # periodo de la media de tendencia sobre closes cerrados
}

_HOLD_MAX_BARS = 30  # tope de barras en posicion si no aparece la barra de dia_salida/hora_salida


def indicators(df, dia_entrada, hora_entrada, dia_salida, hora_salida, n_tend):
    sma_tendencia = df["close"].rolling(window=n_tend, min_periods=n_tend).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    return pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "dow": dow,
            "hour": hour,
        },
        index=df.index,
    )


def generate_signals(df, dia_entrada, hora_entrada, dia_salida, hora_salida, n_tend):
    ind = indicators(df, dia_entrada, hora_entrada, dia_salida, hora_salida, n_tend)

    dow = df.index.dayofweek.to_numpy()
    hour = df.index.hour.to_numpy()
    n = len(df)

    tendencia_ok = (df["close"] > ind["sma_tendencia"]).to_numpy()

    cand_entrada = (dow == dia_entrada) & (hour >= hora_entrada) & tendencia_ok
    cand_salida = (dow == dia_salida) & (hour >= hora_salida)

    iso = df.index.isocalendar()
    week_id = (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    next_allowed = 0
    last_week_entered = None

    for pos in range(n):
        if not cand_entrada[pos]:
            continue
        if pos < next_allowed:
            continue
        if last_week_entered is not None and week_id[pos] == last_week_entered:
            continue  # ya se tomo la barra de entrada de esta semana

        entries[pos] = True
        last_week_entered = week_id[pos]

        limite = min(pos + _HOLD_MAX_BARS, n - 1)
        exit_pos = None
        for j in range(pos + 1, limite + 1):
            if cand_salida[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limite

        exits[exit_pos] = True
        next_allowed = exit_pos + 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits