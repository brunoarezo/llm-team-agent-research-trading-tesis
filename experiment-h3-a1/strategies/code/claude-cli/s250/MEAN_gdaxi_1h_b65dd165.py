import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "d_k": (0.3, 2.0, "float"),
    "tic_mult": (1.2, 4.0, "float"),
    "exit_frac": (0.2, 0.9, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, d_k, tic_mult, exit_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    despl = (close - high) / atr

    vol_median = volume.rolling(atr_n, min_periods=atr_n).median()
    vol_ratio = volume / vol_median

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["despl"] = despl
    out["vol_ratio"] = vol_ratio
    out["signal_low"] = low
    out["signal_high"] = high
    out["signal_close"] = close
    return out


def generate_signals(df, atr_n, d_k, tic_mult, exit_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, d_k, tic_mult, exit_frac, hold_max)
    despl = ind["despl"]
    vol_ratio = ind["vol_ratio"]

    cond_despl = despl < -d_k
    cond_vol = vol_ratio > tic_mult
    entries = (cond_despl & cond_vol).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    bars_in_trade = 0
    sig_low = np.nan
    sig_high = np.nan
    sig_close = np.nan
    target = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = close_arr[i] >= target
            hit_stop = close_arr[i] < sig_low
            hit_time = bars_in_trade >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            # la entrada real ocurre en la apertura de la barra siguiente,
            # pero la posición se registra a partir de esta barra de señal
            # para poder calcular su rango en las salidas.
            sig_low = low_arr[i]
            sig_high = high_arr[i]
            sig_close = close_arr[i]
            target = sig_close + exit_frac * (sig_high - sig_close)
            in_position = True
            bars_in_trade = 0

    return entries, exits