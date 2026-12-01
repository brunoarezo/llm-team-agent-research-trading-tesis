import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_len": (15, 200, "int"),
    "entry_atr": (0.1, 1.5, "float"),
    "exit_atr": (1.0, 5.0, "float"),
    "stop_len": (10, 60, "int"),
    "max_hold": (50, 300, "int"),
}

# Constantes fijas (no son parámetros libres porque no se optimizan):
_ATR_LEN = 40
_VOL_CAP = 2.5
_VOL_MED_LEN = 300


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, break_len, entry_atr, exit_atr, stop_len, max_hold):
    close = df["close"]

    atr = _atr(df, _ATR_LEN)

    # Máximo y mínimo del rango reciente, excluyendo la barra actual
    max_close_prev = close.shift(1).rolling(break_len, min_periods=break_len).max()
    min_close_prev = close.shift(1).rolling(stop_len, min_periods=stop_len).min()

    # Mediana histórica del ATR (hasta la barra actual, sin mirar al futuro)
    atr_median = atr.rolling(_VOL_MED_LEN, min_periods=_VOL_MED_LEN).median()

    breakout_threshold = max_close_prev + entry_atr * atr
    breakout_strength = close - breakout_threshold

    vol_ratio = atr / atr_median

    # Máximo del cierre alcanzado desde una entrada hipotética (uso general,
    # expansivo hacia adelante, solo con información pasada/actual)
    running_max_close = close.cummax()
    trailing_stop_level = running_max_close - exit_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["max_close_prev"] = max_close_prev
    out["min_close_prev"] = min_close_prev
    out["breakout_threshold"] = breakout_threshold
    out["breakout_strength"] = breakout_strength
    out["atr_median"] = atr_median
    out["vol_ratio"] = vol_ratio
    out["running_max_close"] = running_max_close
    out["trailing_stop_level"] = trailing_stop_level
    return out


def generate_signals(df, break_len, entry_atr, exit_atr, stop_len, max_hold):
    close = df["close"]
    n = len(df)

    ind = indicators(df, break_len, entry_atr, exit_atr, stop_len, max_hold)
    atr = ind["atr"]
    max_close_prev = ind["max_close_prev"]
    min_close_prev = ind["min_close_prev"]
    vol_ratio = ind["vol_ratio"]

    valid = atr.notna() & max_close_prev.notna() & min_close_prev.notna() & vol_ratio.notna()

    breakout_cond = close > (max_close_prev + entry_atr * atr)
    vol_filter = vol_ratio <= _VOL_CAP
    raw_entry_cond = (breakout_cond & vol_filter & valid).to_numpy()

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    min_close_prev_arr = min_close_prev.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = 0
    peak_close = -np.inf

    for i in range(n):
        if not in_position:
            if raw_entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                peak_close = close_arr[i]
        else:
            if close_arr[i] > peak_close:
                peak_close = close_arr[i]

            bars_held = i - entry_idx
            cur_atr = atr_arr[i]

            trailing_exit = (
                np.isfinite(cur_atr) and close_arr[i] < (peak_close - exit_atr * cur_atr)
            )
            reversal_exit = (
                np.isfinite(min_close_prev_arr[i]) and close_arr[i] < min_close_prev_arr[i]
            )
            time_exit = bars_held >= max_hold

            if trailing_exit or reversal_exit or time_exit:
                exits[i] = True
                in_position = False
                peak_close = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s