import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "step_pct": (0.25, 1.5, "float"),
    "buf_pct": (0.0, 0.30, "float"),
    "trail_n": (2, 4, "int"),
}


def indicators(df, step_pct, buf_pct, trail_n):
    close = df["close"]
    low = df["low"]

    prev_close = close.shift(1)
    s = step_pct / 100.0
    log_ratio = np.log(1.0 + s)

    # Nivel objetivo: siguiente escalon de la rejilla geometrica por encima
    # del cierre de la barra anterior.
    with np.errstate(invalid="ignore"):
        k = np.floor(np.log(prev_close) / log_ratio)
    level = np.power(1.0 + s, k + 1.0)

    buf_mult = 1.0 + buf_pct / 100.0
    entry_threshold = level * buf_mult

    trail_floor = low.rolling(window=trail_n, min_periods=trail_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["entry_threshold"] = entry_threshold
    out["trail_floor"] = trail_floor
    out["close"] = close
    out["hour"] = df.index.hour
    return out


def generate_signals(df, step_pct, buf_pct, trail_n):
    ind = indicators(df, step_pct, buf_pct, trail_n)

    close = df["close"]
    level = ind["level"]
    entry_threshold = ind["entry_threshold"]
    trail_floor = ind["trail_floor"]
    hour = ind["hour"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = level.notna() & entry_threshold.notna() & (hour != 0)
    raw_entry_signal = valid & (close >= entry_threshold)

    in_position = False
    entry_idx = -1
    entry_level = np.nan
    pending_exit = False  # marca que la condicion de salida se cumplio en hora 0

    for i in range(n):
        h = hour.iloc[i]

        if in_position:
            bars_held = i - entry_idx

            if pending_exit:
                # Estabamos esperando a salir en la barra de las 04:00
                exits.iloc[i] = True
                in_position = False
                pending_exit = False
                entry_idx = -1
                entry_level = np.nan
                continue

            cond_tope = bars_held >= 6
            c = close.iloc[i]
            tf = trail_floor.iloc[i]
            cond_trail = (not pd.isna(tf)) and (c < tf)
            cond_level = c < entry_level

            cond_exit = cond_tope or cond_trail or cond_level

            if cond_exit:
                if h == 0:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_level = np.nan
        else:
            if raw_entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_level = level.iloc[i]

    return entries, exits