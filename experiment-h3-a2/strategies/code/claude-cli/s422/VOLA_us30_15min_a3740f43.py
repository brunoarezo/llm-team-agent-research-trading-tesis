import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (10, 40, "int"),
    "spike_mult": (1.5, 3.5, "float"),
    "close_pct": (0.1, 0.5, "float"),
    "ma_window": (20, 200, "int"),
    "hold_max": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_window, spike_mult, close_pct, ma_window, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    # rango relativo de cada barra respecto al ATR
    range_ratio = tr / atr

    # posicion del cierre dentro del rango de la barra (0 = cierre en el minimo, 1 = en el maximo)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / bar_range

    ma = df["close"].rolling(ma_window, min_periods=ma_window).mean()

    atr_median = atr.rolling(4 * atr_window, min_periods=4 * atr_window).median()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["atr_median"] = atr_median
    return out


def generate_signals(df, atr_window, spike_mult, close_pct, ma_window, hold_max):
    ind = indicators(df, atr_window, spike_mult, close_pct, ma_window, hold_max)

    range_ratio_prev = ind["range_ratio"].shift(1)
    close_pos_prev = ind["close_pos"].shift(1)

    spike_prev = range_ratio_prev > spike_mult
    down_close_prev = close_pos_prev < close_pct
    below_ma = df["close"] < ind["ma"]

    entries = (spike_prev & down_close_prev & below_ma).fillna(False)

    valid = ind["atr"].notna() & ind["ma"].notna() & ind["atr_median"].notna()
    entries = entries & valid

    atr_normalized = ind["atr"] < ind["atr_median"]
    back_above_ma = df["close"] >= ind["ma"]

    n = len(df)
    entries_arr = entries.to_numpy()
    atr_norm_arr = atr_normalized.fillna(False).to_numpy()
    back_ma_arr = back_above_ma.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_held = 0
    for i in range(n):
        if not in_pos:
            if entries_arr[i]:
                in_pos = True
                bars_held = 0
            continue
        bars_held += 1
        if atr_norm_arr[i] or back_ma_arr[i] or bars_held >= hold_max:
            exits_arr[i] = True
            in_pos = False
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits