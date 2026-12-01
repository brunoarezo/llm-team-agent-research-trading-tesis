import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_shock": (1.2, 4.0, "float"),
    "no_continuation_mult": (0.4, 1.6, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, k_shock, no_continuation_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    prev_range = bar_range.shift(1)
    prev_atr = atr.shift(1)
    prev_high = high.shift(1)

    # Detecta si la barra anterior fue la primera de su sesión (cambio de fecha
    # de calendario respecto a la barra que la precede). Solo usa información
    # pasada: comparación entre la barra anterior y la que va antes de ella.
    bar_dates = pd.Series(df.index, index=df.index).dt.date
    is_session_start = (bar_dates != bar_dates.shift(1)).astype(float)
    prev_is_session_start = is_session_start.shift(1)
    prev_is_session_start = prev_is_session_start.fillna(1.0)

    shock_ratio = prev_range / prev_atr
    no_continuation_ratio = bar_range / atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "prev_range": prev_range,
            "prev_atr": prev_atr,
            "prev_high": prev_high,
            "shock_ratio": shock_ratio,
            "no_continuation_ratio": no_continuation_ratio,
            "prev_is_session_start": prev_is_session_start,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_shock, no_continuation_mult, hold_bars):
    ind = indicators(df, atr_n, k_shock, no_continuation_mult, hold_bars)

    shock_bar = (ind["shock_ratio"] > k_shock) & (ind["prev_is_session_start"] < 0.5)
    no_continuation = ind["no_continuation_ratio"] < no_continuation_mult

    entries = (shock_bar & no_continuation).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    # Copias explícitas y arrays creados desde cero para evitar operar sobre
    # vistas de solo lectura de pandas/numpy.
    close_arr = np.array(df["close"].to_numpy(copy=True), dtype=float)
    prev_high_arr = np.array(ind["prev_high"].to_numpy(copy=True), dtype=float)
    entries_arr = np.array(entries.to_numpy(copy=True), dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    shock_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            price_broke_out = (not np.isnan(shock_high)) and (close_arr[i] > shock_high)
            if price_broke_out or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                shock_high = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            shock_high = prev_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits