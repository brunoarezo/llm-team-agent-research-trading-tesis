import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 30, "int"),
    "mult_atr": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_lookback, mult_atr, atr_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    # min_N / max_N de las n_lookback barras cerradas ANTERIORES a la barra
    # t-1 (la barra del barrido). Se calculan con shift(2) para excluir
    # tanto la barra actual (t) como la barra del barrido (t-1).
    min_N = low.shift(2).rolling(n_lookback, min_periods=n_lookback).min()
    max_N = high.shift(2).rolling(n_lookback, min_periods=n_lookback).max()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["min_N"] = min_N
    out["max_N"] = max_N
    out["low_prev"] = low.shift(1)
    out["close_prev"] = close.shift(1)
    out["tr_prev"] = true_range.shift(1)
    out["atr_prev"] = atr.shift(1)
    return out


def generate_signals(df, n_lookback, mult_atr, atr_n, hold_max):
    ind = indicators(df, n_lookback, mult_atr, atr_n, hold_max)

    low_prev = ind["low_prev"]
    close_prev = ind["close_prev"]
    min_N = ind["min_N"]
    max_N = ind["max_N"]
    tr_prev = ind["tr_prev"]
    atr_prev = ind["atr_prev"]

    # (a) el low de t-1 perforó min_N
    cond_a = low_prev < min_N
    # (b) el cierre de t-1 volvió a situarse por encima de min_N
    cond_b = close_prev > min_N
    # (c) el rango verdadero de t-1 fue un evento de liquidez (expansión de rango)
    cond_c = tr_prev > (mult_atr * atr_prev)

    raw_entry = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    max_N_arr = max_N.to_numpy()
    low_prev_arr = low_prev.to_numpy()

    in_position = False
    entry_i = -1
    target = np.nan
    invalid_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i] and not np.isnan(max_N_arr[i]) and not np.isnan(low_prev_arr[i]):
                in_position = True
                entries.iat[i] = True
                entry_i = i
                target = max_N_arr[i]          # objetivo: máximo previo al barrido
                invalid_level = low_prev_arr[i]  # invalidación: mínimo de la barra del barrido
        else:
            hit_target = high_arr[i] >= target
            hit_time = (i - entry_i) >= hold_max
            hit_invalid = close_arr[i] < invalid_level

            if hit_target or hit_time or hit_invalid:
                exits.iat[i] = True
                in_position = False
                entry_i = -1
                target = np.nan
                invalid_level = np.nan

    return entries, exits