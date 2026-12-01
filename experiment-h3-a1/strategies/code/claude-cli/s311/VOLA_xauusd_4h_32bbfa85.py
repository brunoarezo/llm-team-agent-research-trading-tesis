import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (5, 20, "int"),
    "n_largo": (30, 100, "int"),
    "ratio_entrada": (1.1, 2.5, "float"),
    "ratio_salida": (0.7, 1.1, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_corto, n_largo, ratio_entrada, ratio_salida, hold_max):
    atr_corto = _atr(df, n_corto)
    atr_largo = _atr(df, n_largo)
    ratio_vol = atr_corto / atr_largo
    ma_largo = df["close"].rolling(n_largo, min_periods=n_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_vol"] = ratio_vol
    out["ma_largo"] = ma_largo
    return out


def generate_signals(df, n_corto, n_largo, ratio_entrada, ratio_salida, hold_max):
    ind = indicators(df, n_corto, n_largo, ratio_entrada, ratio_salida, hold_max)

    ratio_vol_prev = ind["ratio_vol"].shift(1)
    close_prev = df["close"].shift(1)
    ma_largo_prev = ind["ma_largo"].shift(1)

    cond_entrada = (ratio_vol_prev > ratio_entrada) & (close_prev < ma_largo_prev)
    cond_salida_vol = ratio_vol_prev < ratio_salida
    cond_salida_ma = close_prev > ma_largo_prev

    entries = cond_entrada.fillna(False).to_numpy(copy=True)
    exits = (cond_salida_vol | cond_salida_ma).fillna(False).to_numpy(copy=True)

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exits[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries_series = pd.Series(entries_out, index=df.index)
    exits_series = pd.Series(exits_out, index=df.index)

    return entries_series, exits_series