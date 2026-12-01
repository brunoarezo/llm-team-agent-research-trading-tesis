import pandas as pd
import numpy as np

PARAM_SPACE = {
    "frac_ext": (0.10, 0.45, "float"),
    "mult_atr": (0.9, 2.0, "float"),
    "mult_vol": (0.5, 1.3, "float"),
    "atr_n": (10, 40, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, frac_ext, mult_atr, mult_vol, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    # posición del cierre dentro del rango de la barra (0 = extremo inferior)
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    avg_range = bar_range.rolling(atr_n).mean()
    avg_volume = volume.rolling(atr_n).mean()

    midpoint = low + 0.5 * bar_range

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos
    out["avg_range"] = avg_range
    out["avg_volume"] = avg_volume
    out["midpoint"] = midpoint
    return out


def generate_signals(df, frac_ext, mult_atr, mult_vol, atr_n, hold_bars):
    ind = indicators(df, frac_ext, mult_atr, mult_vol, atr_n, hold_bars)

    close_pos = ind["close_pos"]
    bar_range = ind["bar_range"]
    avg_range = ind["avg_range"]
    avg_volume = ind["avg_volume"]
    midpoint = ind["midpoint"]
    volume = df["volume"]
    close = df["close"]

    valid = avg_range.notna() & avg_volume.notna() & close_pos.notna()

    signal_bar = (
        valid
        & (close_pos < frac_ext)
        & (bar_range > mult_atr * avg_range)
        & (volume < mult_vol * avg_volume)
    )

    # la entrada se ejecuta en la apertura de la barra siguiente
    entries = signal_bar.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    midpoint_arr = midpoint.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        # el punto medio de referencia es el de la barra de señal,
        # que quedó fijado una posición antes de la entrada
        ref_mid = midpoint_arr[i - 1] if i - 1 >= 0 else np.nan
        if np.isnan(ref_mid):
            continue
        limit = min(i + hold_bars, n - 1)
        exit_j = None
        for j in range(i, limit + 1):
            if close_arr[j] > ref_mid:
                exit_j = j
                break
        if exit_j is None:
            exit_j = limit
        exits.iloc[exit_j] = True

    return entries, exits