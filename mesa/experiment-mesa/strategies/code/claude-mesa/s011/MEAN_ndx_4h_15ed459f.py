import pandas as pd
import numpy as np

PARAM_SPACE = {
    "depth_d": (0.02, 0.1, "float"),
    "target_d": (0.8, 1.5, "float"),
    "stop_d": (0.8, 1.8, "float"),
    "hold_max": (14, 30, "int"),
}


def _broker_day_levels(df):
    # Dia de broker: bloques de 6 barras de 4h empezando en 00:00
    # (00,04,08,12,16,20). Para cada barra determinamos a que dia de
    # broker pertenece y calculamos lo_D, hi_D, rng_D del dia ANTERIOR
    # completo (ya cerrado), sin usar ninguna barra del dia en curso.
    idx = df.index
    day_key = idx.normalize()  # fecha calendario a la que pertenece la barra (00:00..20:00 del mismo dia)

    hi = df["high"]
    lo = df["low"]

    # Maximo y minimo de cada dia de broker (usa las 6 barras, incluida la de 00:00 como dato)
    day_hi = hi.groupby(day_key).max()
    day_lo = lo.groupby(day_key).min()

    # Para cada barra, el dia de broker completo inmediatamente anterior
    unique_days = day_hi.index
    prev_day_map = pd.Series(unique_days, index=unique_days).shift(1)

    cur_day_for_bar = day_key
    prev_day_for_bar = cur_day_for_bar.map(prev_day_map)

    lo_D = prev_day_for_bar.map(day_lo)
    hi_D = prev_day_for_bar.map(day_hi)
    lo_D = pd.Series(lo_D.values, index=idx)
    hi_D = pd.Series(hi_D.values, index=idx)
    rng_D = hi_D - lo_D

    return lo_D, hi_D, rng_D


def indicators(df, depth_d, target_d, stop_d, hold_max):
    lo_D, hi_D, rng_D = _broker_day_levels(df)

    threshold = lo_D - depth_d * rng_D
    dist_to_threshold = df["close"] - threshold

    out = pd.DataFrame(index=df.index)
    out["lo_D"] = lo_D
    out["hi_D"] = hi_D
    out["rng_D"] = rng_D
    out["threshold"] = threshold
    out["dist_to_threshold"] = dist_to_threshold
    return out


def generate_signals(df, depth_d, target_d, stop_d, hold_max):
    n = len(df)
    idx = df.index
    close = df["close"].values

    lo_D, hi_D, rng_D = _broker_day_levels(df)
    lo_D_v = lo_D.values
    rng_D_v = rng_D.values

    threshold_v = lo_D_v - depth_d * rng_D_v

    # Barra operable: todas salvo la de 00:00 (la de 00:00 es solo dato
    # para formar el nivel del dia; nunca se opera).
    hour = idx.hour
    operable = hour != 0

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_rng_D = 0.0
    bars_since_entry = 0

    for i in range(n):
        if not operable[i]:
            # Barra no operable (00:00): no se opera, pero si estamos en
            # posicion, el reloj de hold_max sigue avanzando.
            if in_position:
                bars_since_entry += 1
            continue

        if in_position:
            bars_since_entry += 1
            c = close[i]
            target_price = entry_price + target_d * entry_rng_D
            stop_price = entry_price - stop_d * entry_rng_D

            hit_target = c >= target_price
            hit_stop = c <= stop_price
            hit_hold = bars_since_entry >= hold_max

            if hit_target or hit_stop or hit_hold:
                exits[i] = True
                in_position = False
                entry_price = 0.0
                entry_rng_D = 0.0
                bars_since_entry = 0
            continue

        # Sin posicion: evaluar entrada
        rD = rng_D_v[i]
        if np.isnan(rD) or rD == 0:
            continue
        thr = threshold_v[i]
        if np.isnan(thr):
            continue

        c = close[i]
        if c <= thr:
            entries[i] = True
            in_position = True
            entry_price = c
            entry_rng_D = rD
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s