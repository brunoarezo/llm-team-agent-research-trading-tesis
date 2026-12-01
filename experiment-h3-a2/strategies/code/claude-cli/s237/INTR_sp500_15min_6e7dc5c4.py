import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "umbral_ret": (0.5, 2.5, "float"),
    "n_ref": (20, 120, "int"),
    "pct_tics": (0.05, 0.4, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_atr, umbral_ret, n_ref, pct_tics, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    ret = close - close.shift(1)

    vol_threshold = volume.rolling(window=n_ref, min_periods=n_ref).quantile(pct_tics)

    ret_atr_ratio = ret / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret"] = ret
    out["ret_atr_ratio"] = ret_atr_ratio
    out["volume"] = volume
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, n_atr, umbral_ret, n_ref, pct_tics, hold_bars):
    ind = indicators(df, n_atr, umbral_ret, n_ref, pct_tics, hold_bars)

    ret_atr_ratio = ind["ret_atr_ratio"]
    volume = ind["volume"]
    vol_threshold = ind["vol_threshold"]

    condicion_desplazamiento = ret_atr_ratio < -umbral_ret
    condicion_baja_actividad = volume < vol_threshold

    signal_bar = condicion_desplazamiento & condicion_baja_actividad
    signal_bar = signal_bar.fillna(False)

    entries = signal_bar.copy()

    high = df["high"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_idx = np.flatnonzero(signal_bar.to_numpy())
    high_vals = high.to_numpy()

    for i in signal_idx:
        signal_high = high_vals[i]
        exit_i = min(i + hold_bars, n - 1)
        early_exit_i = None
        start = i + 1
        end = min(i + hold_bars, n - 1)
        for j in range(start, end + 1):
            if high_vals[j] >= signal_high:
                early_exit_i = j
                break
        final_i = early_exit_i if early_exit_i is not None else exit_i
        exits.iloc[final_i] = True

    return entries, exits