import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.2, 3.0, "float"),
    "ma_n": (10, 80, "int"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_n, atr_mult, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    # ATR de referencia calculado con las atr_n barras que terminan en t-2,
    # excluyendo la propia barra de expansión (t-1) para no contaminar el
    # promedio con el rango que se quiere detectar como anómalo.
    atr_baseline = tr.rolling(atr_n, min_periods=atr_n).mean().shift(2)
    tr_prev = tr.shift(1)  # rango verdadero de la barra t-1

    high_prev = high.shift(1)
    low_prev = low.shift(1)
    close_prev = close.shift(1)
    range_prev = (high_prev - low_prev).replace(0, np.nan)
    close_pos_prev = (close_prev - low_prev) / range_prev

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    ma_prev = ma.shift(1)

    expansion_ratio = tr_prev / atr_baseline.replace(0, np.nan)
    mid_prev = (high_prev + low_prev) / 2.0
    no_new_low = (low >= low_prev).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_baseline"] = atr_baseline
    out["tr_prev"] = tr_prev
    out["expansion_ratio"] = expansion_ratio
    out["close_pos_prev"] = close_pos_prev
    out["ma_prev"] = ma_prev
    out["mid_prev"] = mid_prev
    out["no_new_low"] = no_new_low
    return out


def generate_signals(df, atr_n, atr_mult, ma_n, hold_max):
    ind = indicators(df, atr_n, atr_mult, ma_n, hold_max)
    close = df["close"]
    low = df["low"]

    expansion = ind["tr_prev"] > (atr_mult * ind["atr_baseline"])
    lower_third = ind["close_pos_prev"] <= (1.0 / 3.0)
    below_ma = close.shift(1) < ind["ma_prev"]
    no_new_low = low >= low.shift(1)

    entries_raw = (expansion & lower_third & below_ma & no_new_low).fillna(False)
    mid_target = ind["mid_prev"]

    n = len(df)
    entries_arr_in = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    mid_arr = mid_target.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_arr[i] > target or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                target = np.nan
                bars_held = 0

        if not in_position and entries_arr_in[i] and not np.isnan(mid_arr[i]):
            entries[i] = True
            in_position = True
            bars_held = 0
            target = mid_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits