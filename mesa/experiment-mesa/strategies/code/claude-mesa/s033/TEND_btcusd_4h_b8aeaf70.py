import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (6, 20, "int"),
    "dd_max": (0.3, 1.5, "float"),
    "hold": (4, 15, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr


def _max_drawdown_window(close, n):
    # máxima caída pico-a-valle (en valor absoluto, no porcentaje) dentro
    # de una ventana móvil de n barras terminando en cada t, usando solo
    # datos pasados/presentes (sin shift negativo).
    vals = close.values
    length = len(vals)
    out = np.full(length, np.nan)
    for i in range(length):
        if i - n + 1 < 0:
            continue
        window = vals[i - n + 1: i + 1]
        running_max = window[0]
        max_dd = 0.0
        for v in window:
            if v > running_max:
                running_max = v
            dd = running_max - v
            if dd > max_dd:
                max_dd = dd
        out[i] = max_dd
    return pd.Series(out, index=close.index)


def indicators(df, n, dd_max, hold, stop_atr):
    close = df["close"]

    atr14 = _atr(df, 14)
    # ATR_pre: ATR(14) calculado sobre las 14 barras que terminan en t-n,
    # es decir, el valor de ATR en el instante t-n (estrictamente anterior
    # a la ventana de camino que termina en t).
    atr_pre = atr14.shift(n)

    maxdd = _max_drawdown_window(close, n)

    threshold = dd_max * atr_pre * math.sqrt(n / 8.0)

    close_shift_n = close.shift(n)
    advance_trigger = close - close_shift_n  # distancia del avance (continuo)

    eligible = maxdd <= threshold

    out = pd.DataFrame(index=df.index)
    out["atr_pre"] = atr_pre
    out["maxdd"] = maxdd
    out["threshold"] = threshold
    out["advance_trigger"] = advance_trigger
    out["eligible"] = eligible.astype(float)

    return out


def generate_signals(df, n, dd_max, hold, stop_atr):
    close = df["close"]
    ind = indicators(df, n, dd_max, hold, stop_atr)

    atr_pre = ind["atr_pre"]
    maxdd = ind["maxdd"]
    threshold = ind["threshold"]
    advance_trigger = ind["advance_trigger"]

    valid = atr_pre.notna() & maxdd.notna() & threshold.notna()

    long_condition = (advance_trigger > 0) & (maxdd <= threshold) & valid

    entries = long_condition.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = None
    entry_atr_pre = None
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.values
    close_arr = close.values
    atr_pre_arr = atr_pre.values

    exits_arr = np.full(n_bars, False)

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * entry_atr_pre
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            hit_hold = bars_in_trade >= hold

            if hit_stop or hit_hold:
                exits_arr[i] = True
                in_position = False
                entry_price = None
                entry_atr_pre = None
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr_pre = atr_pre_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits