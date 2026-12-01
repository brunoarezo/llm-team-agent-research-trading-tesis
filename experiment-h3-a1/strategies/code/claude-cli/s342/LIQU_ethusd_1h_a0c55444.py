import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 40, "int"),
    "mult_tics": (1.2, 4.0, "float"),
    "frac_recupero": (0.3, 0.9, "float"),
    "sl_frac": (0.1, 1.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_lookback, mult_tics, frac_recupero, sl_frac, hold_max):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]
    rng = (high - low).replace(0, np.nan)

    min_low_prev = low.shift(1).rolling(n_lookback).min()
    avg_vol_prev = volume.shift(1).rolling(n_lookback).mean()

    cond_low = (low < min_low_prev).astype(float)
    vol_ratio = volume / avg_vol_prev
    cond_vol = (vol_ratio >= mult_tics).astype(float)
    recupero = (close - low) / rng
    cond_recupero = (recupero >= frac_recupero).astype(float)

    capitulacion = ((cond_low > 0) & (cond_vol > 0) & (cond_recupero > 0)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["min_low_prev"] = min_low_prev
    out["avg_vol_prev"] = avg_vol_prev
    out["vol_ratio"] = vol_ratio
    out["recupero_frac"] = recupero
    out["cond_low"] = cond_low
    out["cond_vol"] = cond_vol
    out["cond_recupero"] = cond_recupero
    out["capitulacion"] = capitulacion
    return out


def generate_signals(df, n_lookback, mult_tics, frac_recupero, sl_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, n_lookback, mult_tics, frac_recupero, sl_frac, hold_max)
    capitulacion = ind["capitulacion"] > 0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    signal_high = np.nan
    signal_low = np.nan
    signal_rng = np.nan

    cap_arr = capitulacion.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close.iloc[i]
            stop_level = signal_low - sl_frac * signal_rng
            if (c >= signal_high) or (c < stop_level) or (bars_held >= hold_max):
                exits.iloc[i] = True
                in_position = False
                signal_high = np.nan
                signal_low = np.nan
                signal_rng = np.nan
            continue

        # Not in position: check if previous bar was a capitulation signal
        if i > 0 and cap_arr[i - 1]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            signal_high = high.iloc[i - 1]
            signal_low = low.iloc[i - 1]
            signal_rng = signal_high - signal_low
            if not np.isfinite(signal_rng) or signal_rng == 0:
                # degenerate range, avoid invalid stop; skip this entry
                entries.iloc[i] = False
                in_position = False

    return entries, exits