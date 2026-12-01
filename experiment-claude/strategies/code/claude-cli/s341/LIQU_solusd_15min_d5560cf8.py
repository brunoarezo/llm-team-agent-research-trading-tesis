import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "k_range": (1.5, 4.0, "float"),
    "k_vol": (1.2, 3.0, "float"),
    "target_mult": (0.2, 1.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, atr_len, k_range, k_vol, target_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_len).mean()
    atr_lagged = atr.shift(2)

    bar_range = (high - low).shift(1)
    low_prev = low.shift(1)
    close_prev = close.shift(1)

    vol_mean_lagged = volume.rolling(atr_len).mean().shift(2)
    vol_prev = volume.shift(1)

    recovery_level = low_prev + 0.6 * bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_lagged"] = atr_lagged
    out["bar_range"] = bar_range
    out["range_ratio"] = bar_range / atr_lagged
    out["low_prev"] = low_prev
    out["close_prev"] = close_prev
    out["recovery_level"] = recovery_level
    out["vol_prev"] = vol_prev
    out["vol_mean_lagged"] = vol_mean_lagged
    out["vol_ratio"] = vol_prev / vol_mean_lagged
    return out


def generate_signals(df, atr_len, k_range, k_vol, target_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_len, k_range, k_vol, target_mult, hold_max)

    bar_range = ind["bar_range"]
    atr_lagged = ind["atr_lagged"]
    low_prev = ind["low_prev"]
    close_prev = ind["close_prev"]
    recovery_level = ind["recovery_level"]
    vol_prev = ind["vol_prev"]
    vol_mean_lagged = ind["vol_mean_lagged"]

    # look_low fijo e implícito a la ventana del ATR para no añadir un
    # parámetro que solo afectaría al dimensionamiento del filtro de barrido;
    # en su lugar se referencia directamente a atr_len como ventana de barrido.
    rolling_low_prev = low.shift(1).rolling(atr_len).min()

    cond_range = bar_range > (k_range * atr_lagged)
    cond_sweep = low_prev <= rolling_low_prev
    cond_recovery = close_prev >= recovery_level
    cond_volume = vol_prev > (k_vol * vol_mean_lagged)

    entries = cond_range & cond_sweep & cond_recovery & cond_volume
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_atr = np.nan
    stop_level = np.nan
    bars_in_trade = 0
    in_position = False

    close_vals = close.values
    entries_vals = entries.values
    atr_lagged_vals = atr_lagged.values
    low_prev_vals = low_prev.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target_price = entry_price + target_mult * entry_atr
            c = close_vals[i]
            hit_target = c >= target_price
            hit_stop = c <= stop_level
            hit_time = bars_in_trade >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                stop_level = np.nan
                bars_in_trade = 0
            continue

        if entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_lagged_vals[i]
            stop_level = low_prev_vals[i]
            bars_in_trade = 0

    return entries, exits