import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "q": (0.1, 0.45, "float"),
}


def _nth_order_stat(values: pd.Series, window: int, k: int, descending: bool) -> pd.Series:
    """
    Calcula, de forma causal, el k-esimo valor mas alto (descending=True) o
    mas bajo (descending=False) dentro de las `window` barras INMEDIATAMENTE
    ANTERIORES a cada punto (excluye la barra actual via shift(1)).
    """
    shifted = values.shift(1)

    def stat(arr):
        if np.any(np.isnan(arr)):
            return np.nan
        s = np.sort(arr)
        if descending:
            idx = len(s) - k  # k-esimo mas grande, en array ascendente
        else:
            idx = k - 1  # k-esimo mas chico
        if idx < 0 or idx >= len(s):
            return np.nan
        return s[idx]

    return shifted.rolling(window=window, min_periods=window).apply(stat, raw=True)


def _build_levels(df, n, q):
    n = int(round(n))
    n = max(2, n)
    k_in = max(1, int(round(q * n)))

    m = max(1, int(round(n / 3)))
    k_out = max(1, int(round(q * m)))

    operable = df.index.hour != 0
    sub = df.loc[operable]

    h_level_sub = _nth_order_stat(sub["high"], n, k_in, descending=True)
    l_level_sub = _nth_order_stat(sub["low"], m, k_out, descending=False)

    h_level = h_level_sub.reindex(df.index)
    l_level = l_level_sub.reindex(df.index)

    return h_level, l_level, operable, n


def indicators(df, n, q):
    h_level, l_level, operable, _n = _build_levels(df, n, q)

    out = pd.DataFrame(index=df.index)
    out["h_level_entry"] = h_level
    out["l_level_exit"] = l_level
    out["operable"] = operable.astype(float)
    return out


def generate_signals(df, n, q):
    h_level, l_level, operable, n_eff = _build_levels(df, n, q)

    close = df["close"]

    entry_raw = (close > h_level) & operable
    exit_raw = (close < l_level) & operable

    entry_raw = entry_raw.fillna(False).to_numpy()
    exit_raw = exit_raw.fillna(False).to_numpy()

    cycle_budget = 5 * n_eff
    n_bars = len(df)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n_bars):
        if not in_position:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            hit_signal_exit = exit_raw[i]
            hit_time_exit = (i - entry_idx) >= cycle_budget
            if hit_signal_exit or hit_time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits