import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (3, 20, "int"),
    "n_slow": (10, 60, "int"),
    "m": (2, 20, "int"),
}


def _compute(df, n_fast, n_slow, m):
    """Calcula todas las series continuas e intermedias necesarias,
    usando en cada barra solo información disponible hasta esa barra
    (sin shift(-n), sin center=True, sin estadísticos de toda la serie)."""

    close = df["close"]
    high = df["high"]

    ma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()
    ma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()

    ma_fast_prev = ma_fast.shift(1)
    ma_slow_prev = ma_slow.shift(1)

    cross_up = (ma_fast > ma_slow) & (ma_fast_prev <= ma_slow_prev)
    above_slow = close > ma_slow

    raw_entry_cond = cross_up & above_slow
    raw_entry_cond = raw_entry_cond.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    highest_since_entry = np.full(n, np.nan)
    bars_no_new_high = np.zeros(n, dtype=int)

    in_position = False
    cur_high_water = -np.inf
    cur_bars_no_new_high = 0

    close_vals = close.values
    high_vals = high.values
    ma_slow_vals = ma_slow.values
    entry_cond_vals = raw_entry_cond.values

    for i in range(n):
        if not in_position:
            cur_bars_no_new_high = 0
            if entry_cond_vals[i]:
                in_position = True
                cur_high_water = high_vals[i]
                cur_bars_no_new_high = 0
                entries[i] = True
            highest_since_entry[i] = cur_high_water if in_position else np.nan
            bars_no_new_high[i] = cur_bars_no_new_high
        else:
            # actualizar el máximo alcanzado desde la entrada con el high de la barra actual
            if high_vals[i] > cur_high_water:
                cur_high_water = high_vals[i]
                cur_bars_no_new_high = 0
            else:
                cur_bars_no_new_high += 1

            highest_since_entry[i] = cur_high_water
            bars_no_new_high[i] = cur_bars_no_new_high

            momentum_exit = cur_bars_no_new_high >= m
            ma_exit = (not np.isnan(ma_slow_vals[i])) and (close_vals[i] < ma_slow_vals[i])

            if momentum_exit or ma_exit:
                exits[i] = True
                in_position = False
                cur_high_water = -np.inf
                cur_bars_no_new_high = 0

    highest_since_entry_s = pd.Series(highest_since_entry, index=df.index)
    bars_no_new_high_s = pd.Series(bars_no_new_high, index=df.index)
    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return {
        "ma_fast": ma_fast,
        "ma_slow": ma_slow,
        "ma_diff": ma_fast - ma_slow,
        "above_slow": above_slow,
        "cross_up": cross_up,
        "highest_since_entry": highest_since_entry_s,
        "bars_no_new_high": bars_no_new_high_s,
        "entries": entries_s,
        "exits": exits_s,
    }


def indicators(df, n_fast, n_slow, m):
    res = _compute(df, n_fast, n_slow, m)
    out = pd.DataFrame(
        {
            "ma_fast": res["ma_fast"],
            "ma_slow": res["ma_slow"],
            "ma_diff": res["ma_diff"],
            "highest_since_entry": res["highest_since_entry"],
            "bars_no_new_high": res["bars_no_new_high"],
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_fast, n_slow, m):
    res = _compute(df, n_fast, n_slow, m)
    entries = res["entries"].astype(bool)
    exits = res["exits"].astype(bool)
    return entries, exits