import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 20, "int"),
    "hold_bars": (2, 20, "int"),
    "n_stop": (2, 20, "int"),
}


def indicators(df, hora_entrada, hold_bars, n_stop):
    close = df["close"]

    # Agrupador de sesión (día calendario del índice, sin usar info futura).
    day = df.index.normalize()

    # Media expanding de closes DENTRO de la sesión en curso, inclusive la
    # barra actual (causal: solo usa closes ya cerrados de ese mismo día
    # hasta la fila i).
    expanding_mean_close = (
        close.groupby(day).expanding().mean().reset_index(level=0, drop=True)
    )

    # Mínimo móvil de los `n_stop` closes previos, inclusive la barra actual
    # (ventana hacia atrás, sin look-ahead).
    rolling_min_close = close.rolling(window=n_stop, min_periods=n_stop).min()

    # Marca de la barra candidata a entrada: apertura exactamente en
    # `hora_entrada` (UTC), minuto 0 -> una sola barra 15min por día.
    is_entry_hour = (
        (df.index.hour == hora_entrada) & (df.index.minute == 0)
    ).astype(float)

    out = pd.DataFrame(
        {
            "expanding_mean_close": expanding_mean_close,
            "rolling_min_close": rolling_min_close,
            "is_entry_hour": is_entry_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hold_bars, n_stop):
    ind = indicators(df, hora_entrada, hold_bars, n_stop)
    close = df["close"]
    n = len(df)

    # Debilidad: el close de la barra PREVIA está por debajo de la media
    # expanding de la sesión calculada también en esa barra previa. Se usa
    # shift(1) sobre ambas series para que, evaluado en la barra de entrada
    # i, solo intervengan datos materializados hasta i-1.
    weakness_prev_bar = close.shift(1) < ind["expanding_mean_close"].shift(1)

    is_hour = (df.index.hour == hora_entrada) & (df.index.minute == 0)

    candidate_entries = (is_hour & weakness_prev_bar).fillna(False)

    # Nivel de stop: mínimo de los `n_stop` closes previos A la barra de
    # entrada (no incluye la propia barra de entrada): shift(1) sobre el
    # rolling-min ya causal.
    stop_level_series = ind["rolling_min_close"].shift(1)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    candidate_pos = np.where(candidate_entries.to_numpy())[0]
    close_vals = close.to_numpy()
    stop_vals = stop_level_series.to_numpy()

    last_exit_pos = -1
    for pos in candidate_pos:
        if pos <= last_exit_pos:
            # Ya hay una posición abierta de un disparo anterior: no se
            # apila una segunda entrada mientras la primera sigue viva.
            continue
        stop_level = stop_vals[pos]
        if np.isnan(stop_level):
            # Sin suficiente historia causal para fijar el stop: no operar.
            continue

        entries[pos] = True
        target_exit = min(pos + hold_bars, n - 1)

        exit_pos = target_exit
        for j in range(pos + 1, target_exit + 1):
            if close_vals[j] < stop_level:
                exit_pos = j
                break

        exits[exit_pos] = True
        last_exit_pos = exit_pos

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits