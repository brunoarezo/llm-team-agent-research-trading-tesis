import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (30, 90, "int"),
    "m_exit": (10, 40, "int"),
    "atr_period": (10, 30, "int"),
    "range_mult": (0.8, 2.0, "float"),
    "stop_atr": (1.5, 4.0, "float"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, n_entry, m_exit, atr_period, range_mult, stop_atr):
    atr = _atr(df, atr_period)
    bar_range = df["high"] - df["low"]

    donchian_high = df["high"].rolling(window=n_entry, min_periods=n_entry).max().shift(1)
    donchian_low = df["low"].rolling(window=m_exit, min_periods=m_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_threshold"] = atr * range_mult
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    return out


def generate_signals(df, n_entry, m_exit, atr_period, range_mult, stop_atr):
    ind = indicators(df, n_entry, m_exit, atr_period, range_mult, stop_atr)

    close = df["close"]
    atr = ind["atr"]
    bar_range = ind["bar_range"]
    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]

    breakout_cond = close > donchian_high
    range_cond = bar_range > (range_mult * atr)

    entries = (breakout_cond & range_cond).fillna(False)
    entries = entries.copy()

    donchian_exit = (close < donchian_low).fillna(False)

    n = len(df)
    close_vals = close.to_numpy(dtype=float)
    atr_vals = atr.to_numpy(dtype=float)
    entries_vals = entries.to_numpy(dtype=bool)
    donchian_exit_vals = donchian_exit.to_numpy(dtype=bool)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    highest_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                highest_since_entry = close_vals[i]
            continue

        # ya estamos en posicion: actualizar el maximo alcanzado desde la entrada
        if close_vals[i] > highest_since_entry:
            highest_since_entry = close_vals[i]

        atr_i = atr_vals[i]
        trailing_stop_hit = False
        if not np.isnan(atr_i):
            trailing_stop_hit = close_vals[i] < (highest_since_entry - stop_atr * atr_i)

        exit_signal = donchian_exit_vals[i] or trailing_stop_hit

        if exit_signal:
            exits_arr[i] = True
            in_position = False
            highest_since_entry = -np.inf

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits