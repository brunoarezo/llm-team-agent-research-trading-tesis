import numpy as np
import pandas as pd

PARAM_SPACE = {
    "depth_d": (0.02, 0.30, "float"),
    "target_d": (0.10, 1.20, "float"),
    "stop_d": (0.20, 1.30, "float"),
    "hold_max": (3, 20, "int"),
}


def _previous_day_levels(df):
    """Para cada barra, calcula lo/hi/rng del dia de broker INMEDIATAMENTE
    ANTERIOR y ya cerrado (usa las 6 barras de ese dia: 00,04,08,12,16,20)."""
    day_key = df.index.floor("D")

    daily_low = df["low"].groupby(day_key).min()
    daily_high = df["high"].groupby(day_key).max()

    daily_low = daily_low.sort_index()
    daily_high = daily_high.sort_index()
    daily_rng = daily_high - daily_low

    # Dia anterior (shift de 1 fila en la serie diaria, no de la intradia)
    prev_low = daily_low.shift(1)
    prev_high = daily_high.shift(1)
    prev_rng = daily_rng.shift(1)

    lo_prev = prev_low.reindex(day_key)
    hi_prev = prev_high.reindex(day_key)
    rng_prev = prev_rng.reindex(day_key)

    lo_prev.index = df.index
    hi_prev.index = df.index
    rng_prev.index = df.index

    return lo_prev, hi_prev, rng_prev


def indicators(df, depth_d, target_d, stop_d, hold_max):
    lo_prev, hi_prev, rng_prev = _previous_day_levels(df)

    entry_level = lo_prev - depth_d * rng_prev

    hour = pd.Series(df.index.hour, index=df.index)
    is_operable = (hour != 0).astype(float)

    out = pd.DataFrame(
        {
            "lo_prev": lo_prev,
            "hi_prev": hi_prev,
            "rng_prev": rng_prev,
            "entry_level": entry_level,
            "is_operable": is_operable,
        },
        index=df.index,
    )
    return out


def generate_signals(df, depth_d, target_d, stop_d, hold_max):
    lo_prev, hi_prev, rng_prev = _previous_day_levels(df)
    entry_level = lo_prev - depth_d * rng_prev

    hour = pd.Series(df.index.hour, index=df.index)
    operable = (hour != 0).to_numpy()

    close_arr = df["close"].to_numpy(dtype=float)
    level_arr = entry_level.to_numpy(dtype=float)
    rng_arr = rng_prev.to_numpy(dtype=float)
    valid = (~np.isnan(level_arr)) & (~np.isnan(rng_arr)) & (rng_arr > 0)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_rng = 0.0
    bars_held = 0

    for i in range(n):
        if not operable[i]:
            # las barras de 00:00 nunca se operan; cualquier salida que caiga
            # aqui queda diferida automaticamente a la siguiente barra operable
            continue

        if in_position:
            bars_held += 1
            price = close_arr[i]
            hit_target = price >= entry_price + target_d * entry_rng
            hit_stop = price <= entry_price - stop_d * entry_rng
            hit_hold = bars_held >= int(hold_max)
            if hit_target or hit_stop or hit_hold:
                exits[i] = True
                in_position = False
        else:
            if valid[i] and close_arr[i] <= level_arr[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_rng = rng_arr[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits