import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_asc": (2, 6, "int"),
    "hold_max": (4, 24, "int"),
    "n_break": (1, 4, "int"),
}


def _streak(cond):
    """Longitud de la racha de True consecutivos terminando en cada barra
    (sin mirar al futuro: solo usa valores presentes y pasados)."""
    vals = cond.to_numpy(dtype=bool)
    out = np.zeros(len(vals), dtype=int)
    run = 0
    for i in range(len(vals)):
        if vals[i]:
            run += 1
        else:
            run = 0
        out[i] = run
    return out


def indicators(df, n_asc, hold_max, n_break):
    high = df["high"]
    low = df["low"]

    higher_high = high > high.shift(1)
    higher_low = low > low.shift(1)
    lower_low = low < low.shift(1)

    hour = pd.Series(df.index.hour, index=df.index)
    hour_ok = (hour >= 16) & (hour <= 22)

    asc_cond = higher_high & higher_low
    valid_bar = asc_cond & hour_ok  # barra de escalera y dentro del horario de contado
    desc_cond = lower_low

    asc_streak = pd.Series(_streak(valid_bar), index=df.index)
    desc_streak = pd.Series(_streak(desc_cond), index=df.index)

    out = pd.DataFrame(
        {
            "higher_high": higher_high,
            "higher_low": higher_low,
            "hour": hour,
            "hour_ok": hour_ok,
            "valid_bar": valid_bar,
            "asc_streak": asc_streak,
            "lower_low": lower_low,
            "desc_streak": desc_streak,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_asc, hold_max, n_break):
    n = len(df)
    hour = df.index.hour

    higher_high = (df["high"] > df["high"].shift(1)).to_numpy()
    higher_low = (df["low"] > df["low"].shift(1)).to_numpy()
    hour_ok = (hour >= 16) & (hour <= 22)
    valid_bar = higher_high & higher_low & hour_ok
    desc_cond = (df["low"] < df["low"].shift(1)).to_numpy()

    asc_streak = _streak(pd.Series(valid_bar, index=df.index))
    desc_streak = _streak(pd.Series(desc_cond, index=df.index))

    entry_cond_t = asc_streak >= n_asc  # escalera de n_asc barras terminando en t

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    if n > 1:
        in_position = False
        i = 0
        while i < n - 1:
            next_hour_ok = 16 <= hour[i + 1] <= 22
            if (not in_position) and entry_cond_t[i] and next_hour_ok:
                entry_bar = i + 1
                entries[entry_bar] = True
                in_position = True

                max_check = min(entry_bar + hold_max - 1, n - 2)
                exit_open_bar = None
                s = entry_bar
                while s <= max_check:
                    if desc_streak[s] >= n_break:
                        exit_open_bar = s + 1
                        break
                    s += 1

                if exit_open_bar is None:
                    exit_open_bar = min(entry_bar + hold_max, n - 1)
                if exit_open_bar >= n:
                    exit_open_bar = n - 1
                if hour[exit_open_bar] == 0 and exit_open_bar + 1 < n:
                    exit_open_bar += 1

                exits[exit_open_bar] = True
                in_position = False
                i = exit_open_bar
            else:
                i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits