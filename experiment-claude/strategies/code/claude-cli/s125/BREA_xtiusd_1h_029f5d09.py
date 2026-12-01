import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (10, 80, "int"),
    "atr_n": (5, 40, "int"),
    "k_atr": (1.0, 5.0, "float"),
    "exp_look": (5, 40, "int"),
    "hold_max": (10, 200, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_canal, atr_n, k_atr, exp_look, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Máximo de canal de las n_canal barras previas, excluyendo la actual
    canal_max = df["high"].rolling(window=n_canal, min_periods=n_canal).max().shift(1)

    # ATR de hace exp_look barras, para comparar expansión sostenida
    atr_prev = atr.shift(exp_look)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["canal_max"] = canal_max
    out["atr_prev"] = atr_prev
    out["atr_expandido"] = atr > atr_prev
    out["ruptura"] = df["close"] > canal_max
    return out


def generate_signals(df, n_canal, atr_n, k_atr, exp_look, hold_max):
    ind = indicators(df, n_canal, atr_n, k_atr, exp_look, hold_max)

    entries_raw = ind["ruptura"] & ind["atr_expandido"]
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    close = df["close"].values
    atr_vals = ind["atr"].values
    entries_vals = entries_raw.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    max_close_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if entries_vals[i] and not math.isnan(atr_vals[i]):
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                max_close_since_entry = close[i]
                continue
        else:
            bars_in_pos += 1
            if close[i] > max_close_since_entry:
                max_close_since_entry = close[i]

            atr_i = atr_vals[i]
            trailing_stop = max_close_since_entry - k_atr * atr_i if not math.isnan(atr_i) else -np.inf

            exit_signal = (close[i] < trailing_stop) or (bars_in_pos >= hold_max)

            if exit_signal:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                max_close_since_entry = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits