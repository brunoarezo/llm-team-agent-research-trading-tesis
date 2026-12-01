import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_tramo": (2, 6, "int"),
    "d_desacel": (0.3, 1.0, "float"),
    "hold": (10, 40, "int"),
}


def indicators(df, n_tramo, d_desacel, hold):
    close = df["close"]

    # Descenso de cada barra: d_i = C_{i-1} - C_i (positivo si la barra bajo)
    d = -close.diff()

    # Profundidad del tramo: C_{t-n_tramo} - C_t (suma de los descensos del tramo)
    depth = close.shift(n_tramo) - close

    # Umbral de profundidad: 1.0 * std(retornos cierre-a-cierre, 20 barras) * C_t * sqrt(n_tramo)
    returns = close.pct_change()
    vol20 = returns.rolling(20).std()
    threshold = vol20 * close * math.sqrt(n_tramo)

    # Constante de profundidad: todas las barras del tramo (t-n_tramo+1 .. t) bajaron
    all_down_min = d.rolling(n_tramo).min()

    # Media de referencia para el eje de desaceleracion: EXCLUYE la barra de decision t.
    # Cubre d_{t-1} .. d_{t-n_tramo+1}, es decir n_tramo-1 terminos.
    mean_ref = d.shift(1).rolling(max(n_tramo - 1, 1)).mean()

    # Razon desaceleracion: d_t / media_ref (comparado luego contra d_desacel)
    ratio = d / mean_ref

    out = pd.DataFrame(index=df.index)
    out["d"] = d
    out["depth"] = depth
    out["threshold"] = threshold
    out["all_down_min"] = all_down_min
    out["mean_ref"] = mean_ref
    out["ratio"] = ratio
    return out


def generate_signals(df, n_tramo, d_desacel, hold):
    ind = indicators(df, n_tramo, d_desacel, hold)
    close = df["close"]
    n = len(df)
    hour = df.index.hour

    operable = hour != 0  # la barra de 00:00 no puede ser barra de decision

    valid = (
        ind["mean_ref"].notna()
        & ind["threshold"].notna()
        & ind["all_down_min"].notna()
        & ind["depth"].notna()
        & (ind["mean_ref"] > 0)
    )

    cond_profundidad_constante = ind["all_down_min"] > 0
    cond_profundidad_minima = ind["depth"] >= ind["threshold"]
    cond_eje_desaceleracion = ind["d"] <= (d_desacel * ind["mean_ref"])

    raw_entry = (
        cond_profundidad_constante
        & cond_profundidad_minima
        & cond_eje_desaceleracion
        & operable
        & valid
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(raw_entry.values)

    in_position_until = -1
    hour_vals = hour.values

    for idx in entry_positions:
        # Respeta "sin posicion abierta": ignora senales mientras hay un trade en curso
        if idx <= in_position_until:
            continue

        entries.iloc[idx] = True

        exit_pos = idx + hold
        if exit_pos >= n:
            in_position_until = n - 1
            continue
        if hour_vals[exit_pos] == 0:
            exit_pos += 1
        if exit_pos >= n:
            in_position_until = n - 1
            continue

        exits.iloc[exit_pos] = True
        in_position_until = exit_pos

    return entries, exits