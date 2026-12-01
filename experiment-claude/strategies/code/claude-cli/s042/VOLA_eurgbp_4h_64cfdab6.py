import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "umbral_expansion": (1.2, 3.0, "float"),
    "tercio_umbral": (0.2, 0.45, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, atr_period, umbral_expansion, tercio_umbral, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    rango = high - low
    rango_rel = rango / atr

    posicion_cierre = (close - low) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rango"] = rango
    out["rango_rel"] = rango_rel
    out["posicion_cierre"] = posicion_cierre
    return out


def generate_signals(df, atr_period, umbral_expansion, tercio_umbral, hold_bars):
    ind = indicators(df, atr_period, umbral_expansion, tercio_umbral, hold_bars)

    rango_rel_prev = ind["rango_rel"].shift(1)
    posicion_cierre_prev = ind["posicion_cierre"].shift(1)
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)
    close_prev = df["close"].shift(1)

    barra_expansion_prev = (rango_rel_prev > umbral_expansion) & (
        posicion_cierre_prev < tercio_umbral
    )

    confirmacion = df["close"] > close_prev

    entries = barra_expansion_prev & confirmacion
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_high = np.nan
    stop_low = np.nan

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    high_prev_arr = high_prev.to_numpy()
    low_prev_arr = low_prev.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > target_high
            hit_stop = close_arr[i] < stop_low
            time_out = bars_held >= hold_bars
            if hit_target or hit_stop or time_out:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            if not np.isnan(high_prev_arr[i]) and not np.isnan(low_prev_arr[i]):
                in_position = True
                entry_idx = i
                target_high = high_prev_arr[i]
                stop_low = low_prev_arr[i]
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits