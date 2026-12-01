import pandas as pd
import numpy as np

PARAM_SPACE = {
    "kmax": (1.5, 3.0, "float"),
    "qclose": (0.05, 0.35, "float"),
}


def _broker_day(index):
    return index.normalize()


def indicators(df, kmax, qclose):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR: media de las 48 barras ANTERIORES, sin incluir la barra en curso.
    atr = tr.shift(1).rolling(window=48, min_periods=48).mean()

    rng = high - low
    pos = (close - low) / rng
    pos = pos.where(rng != 0)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["pos"] = pos
    out["kmax_ratio"] = tr / atr
    out["trigger"] = (tr >= kmax * atr) & (pos <= qclose)
    return out


def generate_signals(df, kmax, qclose):
    ind = indicators(df, kmax, qclose)
    trigger = ind["trigger"].fillna(False).to_numpy()

    index = df.index
    n = len(index)
    day_ids = _broker_day(index)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Mapea para cada barra si es la ultima o penultima de su jornada.
    day_codes = day_ids.values
    is_last_of_day = np.zeros(n, dtype=bool)
    for i in range(n):
        if i == n - 1 or day_codes[i + 1] != day_codes[i]:
            is_last_of_day[i] = True

    last_idx_of_day = {}
    for i in range(n):
        last_idx_of_day[day_codes[i]] = i  # se sobreescribe hasta quedar el ultimo

    # Evitar entrar en barra de medianoche (00:00 del broker).
    is_midnight = np.array(
        [(ts.hour == 0 and ts.minute == 0) for ts in index], dtype=bool
    )

    in_position = False
    exit_target_idx = -1

    for i in range(n):
        if in_position:
            if i == exit_target_idx:
                exits[i] = True
                in_position = False
            continue

        if not trigger[i]:
            continue

        # b es la barra actual (i). b no puede ser la ultima ni penultima del dia.
        if is_last_of_day[i]:
            continue
        if i + 1 < n and is_last_of_day[i + 1]:
            # i+1 seria la barra siguiente; si i+1 es ya la ultima del dia,
            # entonces b=i es la penultima -> descartar.
            continue
        if i + 1 >= n:
            continue

        entry_idx = i + 1
        # la entrada debe pertenecer al mismo dia de broker que b
        if day_codes[entry_idx] != day_codes[i]:
            continue
        # no entrar en barra de medianoche
        if is_midnight[entry_idx]:
            continue
        # no debe ser la ultima barra de la jornada (ya filtrado arriba, redundante)
        if is_last_of_day[entry_idx]:
            continue

        target = last_idx_of_day[day_codes[entry_idx]]

        # Si la barra de salida (ultima del dia) fuese la de medianoche,
        # cerrar en la barra inmediatamente anterior.
        if is_midnight[target]:
            target = target - 1
            if target <= entry_idx:
                continue

        entries[entry_idx] = True
        in_position = True
        exit_target_idx = target

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits