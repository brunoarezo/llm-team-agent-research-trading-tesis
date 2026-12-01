import numpy as np
import pandas as pd

PARAM_SPACE = {
    "pre_win": (4, 16, "int"),
    "atr_n": (5, 30, "int"),
    "ret_min": (0.1, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _session_open_bar_flags(index):
    # Marca True en la barra cuya hora coincide con la apertura de contado
    # de Nueva York (14:30 UTC aprox.), False en el resto.
    idx = pd.DatetimeIndex(index)
    hh = idx.hour
    mm = idx.minute
    return (hh == 14) & (mm == 30)


def indicators(df, pre_win, atr_n, ret_min, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    is_open_bar = pd.Series(_session_open_bar_flags(df.index), index=df.index)

    # ATR clásico (rolling, solo pasado) para normalizar el retorno pre-mercado.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Retorno acumulado de las pre_win barras previas a la barra actual
    # (ventana estrictamente anterior, solo con barras ya cerradas).
    close_shift1 = close.shift(1)
    close_shift_win = close.shift(1 + pre_win)
    pre_ret = (close_shift1 - close_shift_win) / close_shift_win

    pre_ret_atr = pre_ret / atr.replace(0, np.nan) * close_shift1

    # Retorno propio de la barra de apertura de contado (close vs open de esa barra).
    open_bar_ret = (close - open_) / open_

    # Nivel mínimo de la barra de apertura de contado, propagado hacia adelante
    # hasta que aparezca una nueva barra de apertura (para el stop estructural).
    open_bar_low = low.where(is_open_bar)
    open_bar_low_ffill = open_bar_low.ffill()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["pre_ret"] = pre_ret
    out["pre_ret_atr"] = pre_ret_atr
    out["open_bar_ret"] = open_bar_ret
    out["is_open_bar"] = is_open_bar.astype(float)
    out["open_bar_low_ref"] = open_bar_low_ffill
    return out


def generate_signals(df, pre_win, atr_n, ret_min, hold_bars):
    ind = indicators(df, pre_win, atr_n, ret_min, hold_bars)
    n = len(df)

    is_open_bar = ind["is_open_bar"] > 0.5
    # Barra de entrada: la siguiente a la barra de apertura de contado.
    is_entry_bar = is_open_bar.shift(1).fillna(False).astype(bool)

    pre_ret_atr_prev = ind["pre_ret_atr"].shift(1)
    open_bar_ret_prev = ind["open_bar_ret"].shift(1)
    open_bar_low_ref_prev = ind["open_bar_low_ref"].shift(1)

    cond_pre = pre_ret_atr_prev > ret_min
    cond_open_bar_up = open_bar_ret_prev > 0.0

    entries = is_entry_bar & cond_pre & cond_open_bar_up
    entries = entries.fillna(False)

    close = df["close"]

    entries_vals = entries.to_numpy()
    close_vals = close.to_numpy()
    low_vals = df["low"].to_numpy()
    stop_ref_vals = open_bar_low_ref_prev.to_numpy()

    exits_vals = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    stop_level = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            hit_stop = (not np.isnan(stop_level)) and (low_vals[i] < stop_level)
            hit_time = bars_in_pos >= hold_bars
            if hit_stop or hit_time:
                exits_vals[i] = True
                in_pos = False
                bars_in_pos = 0
                stop_level = np.nan
                continue

        if entries_vals[i] and not in_pos:
            in_pos = True
            bars_in_pos = 0
            stop_level = stop_ref_vals[i]

    entries_out = pd.Series(entries_vals, index=df.index)
    exits_out = pd.Series(exits_vals, index=df.index)

    return entries_out, exits_out