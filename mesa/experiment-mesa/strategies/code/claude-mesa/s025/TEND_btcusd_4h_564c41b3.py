import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (10, 30, "int"),
    "age_min": (2, 14, "int"),
    "buf_atr": (0.0, 0.3, "float"),
    "hold_bars": (6, 24, "int"),
}


def _atr(df, length=24):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(length, min_periods=length).mean()
    return atr


def _rolling_max_and_age(close, k):
    n = len(close)
    prev_close = close.values
    M = np.full(n, np.nan)
    age = np.full(n, np.nan)

    window = []  # lista de (indice, valor) de las ultimas k barras disponibles para t-1

    for t in range(n):
        # ventana usa close[t-k..t-1]
        start = t - k
        end = t - 1  # inclusive
        if end < 0:
            continue
        lo = max(0, start)
        # construir ventana solo con indices validos
        seg = prev_close[lo:end + 1]
        if len(seg) == 0:
            continue
        idx_max_rel = np.argmax(seg)
        idx_max_abs = lo + idx_max_rel
        M[t] = seg[idx_max_rel]
        # age: numero de barras transcurridas entre la barra que fijo el maximo y t-1
        # si el maximo se fijo en t-1, age=0
        age[t] = end - idx_max_abs

    return pd.Series(M, index=close.index), pd.Series(age, index=close.index)


def indicators(df, k, age_min, buf_atr, hold_bars):
    close = df["close"]
    atr = _atr(df, 24)
    M, age = _rolling_max_and_age(close, k)

    out = pd.DataFrame(index=df.index)
    out["M"] = M
    out["age"] = age
    out["atr24"] = atr
    out["threshold"] = M + buf_atr * atr
    out["close"] = close
    return out


def generate_signals(df, k, age_min, buf_atr, hold_bars):
    close = df["close"]
    n = len(df)
    ind = indicators(df, k, age_min, buf_atr, hold_bars)
    M = ind["M"]
    age = ind["age"]
    atr = ind["atr24"]
    threshold = ind["threshold"]

    hours = df.index.hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    M_vals = M.values
    age_vals = age.values
    atr_vals = atr.values
    threshold_vals = threshold.values
    hour_vals = hours.values

    in_position = False
    entry_M = np.nan
    entry_atr = np.nan
    bars_held = 0

    for t in range(n):
        if hour_vals[t] == 0:
            # la barra 00:00 no abre ni cierra ni cuenta en hold_bars
            continue

        if in_position:
            bars_held += 1
            exit_cond_time = bars_held >= hold_bars
            exit_cond_stop = (not np.isnan(entry_M)) and (not np.isnan(entry_atr)) and \
                (close_vals[t] < entry_M - buf_atr * entry_atr)
            if exit_cond_time or exit_cond_stop:
                exits.iloc[t] = True
                in_position = False
                entry_M = np.nan
                entry_atr = np.nan
                bars_held = 0
                continue

        if not in_position:
            if np.isnan(M_vals[t]) or np.isnan(threshold_vals[t]) or np.isnan(age_vals[t]):
                continue
            cond_break = close_vals[t] > threshold_vals[t]
            cond_age = age_vals[t] >= age_min
            if cond_break and cond_age:
                entries.iloc[t] = True
                in_position = True
                entry_M = M_vals[t]
                entry_atr = atr_vals[t]
                bars_held = 0

    return entries, exits