import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buf": (0.1, 0.8, "float"),
    "na": (5, 40, "int"),
    "hold": (6, 30, "int"),
}


def indicators(df, buf, na, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    idx = df.index
    hours = idx.hour
    day = idx.normalize()

    # --- Nivel: maximo de los high de las barras 00:00,04:00,08:00 de CADA dia ---
    # Solo se "ve" el high en esas horas; en el resto del dia queda NaN.
    level_src = high.where(hours.isin([0, 4, 8]))
    # cummax dentro de cada dia: en una barra dada solo incorpora los high de
    # horas 00/04/08 que ya ocurrieron ANTES (o en) esa misma barra. Como las
    # barras candidatas son 12:00 y 16:00 (posteriores a 00/04/08 en el mismo
    # dia), el valor que ven ya esta completo y es estrictamente pasado.
    nivel = level_src.groupby(day).cummax()
    nivel = nivel.groupby(day).ffill()

    # --- ATR: media del rango verdadero de las ultimas na barras, terminando
    # en la barra ANTERIOR a la actual (shift(1) tras el rolling). ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_raw = tr.rolling(window=int(na), min_periods=int(na)).mean()
    atr = atr_raw.shift(1)  # disponible recien en la barra siguiente a su cierre

    threshold = nivel + buf * atr

    out = pd.DataFrame(
        {
            "nivel": nivel,
            "atr": atr,
            "threshold": threshold,
            "hour": hours,
        },
        index=idx,
    )
    return out


def generate_signals(df, buf, na, hold):
    ind = indicators(df, buf, na, hold)
    close = df["close"]
    nivel = ind["nivel"]
    threshold = ind["threshold"]
    hours = ind["hour"]
    day = df.index.normalize()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    candidate_hours = {12, 16}
    operable_hours_mask = (hours != 0).to_numpy()

    close_vals = close.to_numpy()
    nivel_vals = nivel.to_numpy()
    threshold_vals = threshold.to_numpy()
    hours_vals = hours.to_numpy()
    day_vals = day.to_numpy()

    in_position = False
    entry_level = np.nan
    exit_target_idx = -1
    last_entry_day = None

    hold = int(hold)

    for i in range(n):
        if in_position:
            # Evaluar salidas solo en barras con hora de broker != 00:00
            if operable_hours_mask[i]:
                hit_clock = i >= exit_target_idx
                hit_invalidation = close_vals[i] < entry_level

                if hit_clock or hit_invalidation:
                    exits[i] = True
                    in_position = False
                    entry_level = np.nan
                    exit_target_idx = -1
            continue

        # No hay posicion abierta: evaluar entrada solo en barras candidatas
        if hours_vals[i] in candidate_hours:
            # maximo una operacion por dia de broker
            if last_entry_day is not None and day_vals[i] == last_entry_day:
                continue
            thr = threshold_vals[i]
            if np.isnan(thr):
                continue
            if close_vals[i] > thr:
                entries[i] = True
                in_position = True
                entry_level = nivel_vals[i]
                exit_target_idx = i + hold
                last_entry_day = day_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits