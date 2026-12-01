import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "step_frac": (0.002, 0.05, "float"),
    "w": (3, 40, "int"),
    "buf_atr": (0.0, 0.6, "float"),
    "hold_bars": (2, 24, "int"),
}


def _snap125(x):
    """Valor m*10^n (m en {1,2,5}, n entero) mas cercano a x en escala log."""
    if x is None or not np.isfinite(x) or x <= 0:
        return np.nan
    n = math.floor(math.log10(x))
    best = None
    best_d = None
    for nn in (n - 1, n, n + 1):
        for m in (1, 2, 5):
            c = m * (10.0 ** nn)
            d = abs(math.log(c) - math.log(x))
            if best_d is None or d < best_d:
                best_d = d
                best = c
    return best


def indicators(df, step_frac, w, buf_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24).mean()
    atr_prev = atr.shift(1)

    s_raw = step_frac * prev_close
    S = s_raw.apply(_snap125)

    roll_max_high = high.rolling(w).max().shift(1)

    with np.errstate(divide="ignore", invalid="ignore"):
        n_mult = np.floor(roll_max_high / S) + 1.0
    L = n_mult * S

    entry_threshold = L + buf_atr * atr_prev

    out = pd.DataFrame(
        {
            "S": S,
            "roll_max_high": roll_max_high,
            "L": L,
            "atr_prev": atr_prev,
            "entry_threshold": entry_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, step_frac, w, buf_atr, hold_bars):
    ind = indicators(df, step_frac, w, buf_atr, hold_bars)
    close = df["close"]
    prev_close = close.shift(1)
    hour = df.index.hour

    L = ind["L"]
    atr_prev = ind["atr_prev"]

    cond_hour = pd.Series(np.isin(hour, [12, 16, 20]), index=df.index)
    cond_prev = prev_close <= L
    cond_break = close > (L + buf_atr * atr_prev)
    entries_raw = (cond_hour & cond_prev & cond_break).fillna(False).values

    n = len(df)
    close_vals = close.values
    atr_prev_vals = atr_prev.values
    hour_vals = np.asarray(hour)
    L_vals = L.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position = False
    pending_exit = False
    held = 0
    L_entry = None

    for i in range(n):
        h = hour_vals[i]

        if position:
            if pending_exit:
                if h != 0:
                    exits[i] = True
                    position = False
                    pending_exit = False
                    L_entry = None
                    held = 0
                continue

            if h != 0:
                held += 1

            cond_time = held >= hold_bars

            a = atr_prev_vals[i]
            if np.isfinite(a) and L_entry is not None:
                cond_stop = close_vals[i] < (L_entry - buf_atr * a)
            else:
                cond_stop = False

            if cond_time or cond_stop:
                if h != 0:
                    exits[i] = True
                    position = False
                    L_entry = None
                    held = 0
                else:
                    pending_exit = True
            continue

        else:
            if entries_raw[i]:
                entries[i] = True
                position = True
                L_entry = L_vals[i]
                held = 0
                pending_exit = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s