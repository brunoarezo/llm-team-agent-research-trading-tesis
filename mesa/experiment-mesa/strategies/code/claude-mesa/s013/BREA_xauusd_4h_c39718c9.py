import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_lvl": (15, 100, "int"),
    "deep_min": (0.0, 1.0, "float"),
    "wait_max": (2, 20, "int"),
    "hold_max": (5, 25, "int"),
}


def indicators(df, w_lvl, deep_min, wait_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    # Nivel L: máximo de cierres de las w_lvl barras ya cerradas ANTERIORES
    # a la barra actual (shift(1) antes de rolling evita usar el cierre actual).
    level = close.shift(1).rolling(w_lvl, min_periods=w_lvl).max()

    breakout = close > level

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["atr20"] = atr20
    out["breakout"] = breakout
    out["deep_threshold"] = level - deep_min * atr20
    out["stop_threshold"] = level - 2.0 * atr20
    return out


def generate_signals(df, w_lvl, deep_min, wait_max, hold_max):
    close = df["close"]
    low = df["low"]
    idx = df.index
    n = len(df)

    ind = indicators(df, w_lvl, deep_min, wait_max, hold_max)
    level_arr = ind["level"].to_numpy()
    atr_arr = ind["atr20"].to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    valid = ~np.isnan(level_arr) & ~np.isnan(atr_arr)

    # Hora operable: no abrir/cerrar en la barra de las 00:00 del broker.
    try:
        hours = pd.DatetimeIndex(idx).hour
        hours = np.asarray(hours)
    except Exception:
        hours = np.full(n, -1)
    operable = hours != 0

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    i = 0
    while i < n:
        if not in_position:
            # Buscar quiebre en barra i
            if valid[i] and close_arr[i] > level_arr[i]:
                L = level_arr[i]
                atr_level = atr_arr[i]
                deep_thresh = L - deep_min * atr_level
                break_idx = i

                # Paso 2: buscar devolución exigida dentro de wait_max barras siguientes
                retrace_idx = -1
                limit1 = min(break_idx + wait_max, n - 1)
                for j in range(break_idx + 1, limit1 + 1):
                    if low_arr[j] < deep_thresh:
                        retrace_idx = j
                        break

                if retrace_idx != -1:
                    # Paso 3: buscar reconquista (primer cierre > L) dentro de wait_max
                    # barras siguientes a la devolución
                    reconquer_idx = -1
                    limit2 = min(retrace_idx + wait_max, n - 1)
                    for k in range(retrace_idx + 1, limit2 + 1):
                        if close_arr[k] > L:
                            reconquer_idx = k
                            break

                    if reconquer_idx != -1:
                        entry_bar = reconquer_idx
                        # Diferir si cae en barra no operable (00:00)
                        if not operable[entry_bar]:
                            nb = entry_bar + 1
                            if nb < n and operable[nb] and close_arr[nb] > L:
                                entry_bar = nb
                            else:
                                entry_bar = -1

                        if entry_bar != -1:
                            entries[entry_bar] = True
                            in_position = True
                            entry_idx = entry_bar
                            stop_level = L - 2.0 * atr_level
                            i = entry_bar
                            i += 1
                            continue
            i += 1
        else:
            # Gestionar salida
            bars_held = i - entry_idx
            stop_hit = close_arr[i] < stop_level
            time_hit = bars_held >= hold_max

            if stop_hit or time_hit:
                exit_bar = i
                if not operable[exit_bar]:
                    nb = exit_bar + 1
                    if nb < n:
                        exit_bar = nb
                    else:
                        exit_bar = n - 1
                exits[exit_bar] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan
                i = exit_bar
            i += 1

    # Si queda posición abierta al final, cerrar en la última barra operable
    if in_position:
        last = n - 1
        if not operable[last]:
            for b in range(last, -1, -1):
                if operable[b]:
                    last = b
                    break
        exits[last] = True

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s