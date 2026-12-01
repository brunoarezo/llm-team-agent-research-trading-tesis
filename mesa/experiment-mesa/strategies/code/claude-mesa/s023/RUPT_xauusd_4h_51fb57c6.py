import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_high": (5, 40, "int"),
    "conf_atr": (-1.0, 1.0, "float"),
    "hold": (1, 10, "int"),
}

_ALLOWED_HOURS = {4, 8, 12, 16}
_BLOCKED_HOURS = {0, 20}
_HARD_STOP_BARS = 10


def indicators(df, k_high, conf_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    # Nivel: maximo de los high de las k_high barras previas ya cerradas,
    # sin incluir la barra en curso.
    level = high.shift(1).rolling(k_high, min_periods=k_high).max()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "level": level,
            "hour": hour,
            "high": high,
            "low": low,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_high, conf_atr, hold):
    ind = indicators(df, k_high, conf_atr, hold)

    high = ind["high"].to_numpy()
    low = ind["low"].to_numpy()
    close = ind["close"].to_numpy()
    level = ind["level"].to_numpy()
    atr20 = ind["atr20"].to_numpy()
    hour = ind["hour"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Perforacion en cada una de las 3 barras previas, usando el nivel
    # vigente en esa propia barra (datos ya cerrados, sin informacion futura).
    perforated = high > level
    perf_prev1 = np.roll(perforated, 1)
    perf_prev2 = np.roll(perforated, 2)
    perf_prev3 = np.roll(perforated, 3)
    perf_prev1[:1] = False
    perf_prev2[:2] = False
    perf_prev3[:3] = False
    first_assault = ~(perf_prev1 | perf_prev2 | perf_prev3)

    cond1 = high > level
    cond2 = close >= (level + conf_atr * atr20)
    cond_hour = np.isin(hour, list(_ALLOWED_HOURS))
    valid = ~np.isnan(level) & ~np.isnan(atr20)

    raw_entry = cond1 & cond2 & first_assault & cond_hour & valid

    in_position = False
    entry_i = -1
    entry_low = np.nan
    pending_exit = False

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_i = i
                entry_low = low[i]
                pending_exit = False
            continue

        # En posicion: evaluar si corresponde salir en esta barra.
        bars_held = i - entry_i
        is_operable = hour[i] not in _BLOCKED_HOURS

        if not pending_exit:
            trigger = False
            if close[i] < entry_low:
                trigger = True
            elif bars_held >= hold:
                trigger = True
            elif bars_held >= _HARD_STOP_BARS:
                trigger = True

            if trigger:
                if is_operable:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                else:
                    pending_exit = True
        else:
            if is_operable:
                exits[i] = True
                in_position = False
                pending_exit = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s