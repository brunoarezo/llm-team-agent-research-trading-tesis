import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (6, 14, "int"),
    "n_lookback": (3, 24, "int"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, dia_entrada, hora_entrada, n_lookback, hold_bars):
    idx = df.index
    ret_acum = df["close"].pct_change(n_lookback)

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_dia_hora = (dow == dia_entrada) & (hour == hora_entrada)

    out = pd.DataFrame(index=idx)
    out["ret_acumulado"] = ret_acum
    out["dia_semana"] = dow
    out["hora"] = hour
    out["es_dia_hora_objetivo"] = es_dia_hora.astype(float)
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_lookback, hold_bars):
    idx = df.index
    n = len(idx)

    ret_acum = df["close"].pct_change(n_lookback)

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_dia_hora = (dow == dia_entrada) & (hour == hora_entrada)
    debilitado = ret_acum < 0

    entries = (es_dia_hora & debilitado).fillna(False)

    # Determinar, para cada barra de entrada, cuántas barras faltan hasta el
    # próximo corte semanal idéntico (mismo día y hora, la semana siguiente).
    # Usamos únicamente información pasada/actual: calculamos posiciones
    # enteras de cada timestamp y buscamos la siguiente marca objetivo
    # recorriendo hacia adelante desde cada entrada, sin mirar valores de
    # precio futuros, solo la grilla de tiempos (que es conocida de antemano
    # por la estructura del índice, no por el mercado).
    entries_arr = entries.to_numpy()
    entry_positions = np.flatnonzero(entries_arr)

    exits = pd.Series(False, index=idx)

    if len(entry_positions) > 0:
        # posiciones donde vuelve a cumplirse el mismo día/hora objetivo
        target_positions = np.flatnonzero(es_dia_hora.to_numpy())

        for pos in entry_positions:
            # buscar el siguiente corte semanal estrictamente posterior a pos
            future_targets = target_positions[target_positions > pos]
            if len(future_targets) > 0:
                next_cut = future_targets[0]
                max_hold = next_cut - pos
            else:
                max_hold = n - 1 - pos

            actual_hold = min(hold_bars, max_hold)
            if actual_hold <= 0:
                continue

            exit_pos = pos + actual_hold
            if exit_pos < n:
                exits.iloc[exit_pos] = True

    return entries, exits