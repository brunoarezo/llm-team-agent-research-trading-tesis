import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_atr": (1.2, 3.0, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "reentry_frac": (0.15, 0.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_atr, k_atr, vol_mult, reentry_frac, hold_max):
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

    # ATR medido hasta t-2 (excluye la barra en evaluación como extrema)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    bar_range = high - low
    vol_ma = volume.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    # Posicion del cierre dentro de su propio rango (0 = low, 1 = high)
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    # Condiciones de la barra de capitulacion (evaluadas en la barra t-1 respecto a t)
    is_extreme_range = bar_range > (k_atr * atr)
    closes_lower_third = close_pos <= (1.0 / 3.0)
    vol_confirmed = volume > (vol_mult * vol_ma)

    capitulation_bar = (is_extreme_range & closes_lower_third & vol_confirmed).fillna(False)

    # Umbral de reingreso construido con datos de la barra t-1 (conocido en t)
    reentry_level = low + reentry_frac * bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["vol_ma"] = vol_ma
    out["close_pos"] = close_pos
    out["capitulation_bar"] = capitulation_bar.astype(float)
    out["reentry_level"] = reentry_level
    out["prev_low"] = low.shift(1)
    out["prev_high"] = high.shift(1)
    return out


def generate_signals(df, n_atr, k_atr, vol_mult, reentry_frac, hold_max):
    close = df["close"]
    ind = indicators(df, n_atr, k_atr, vol_mult, reentry_frac, hold_max)

    # La condicion de capitulacion se evalua en t-1: se desplaza a t
    capitulation_prev = ind["capitulation_bar"].shift(1).fillna(0).astype(bool)
    reentry_level_prev = ind["reentry_level"].shift(1)

    reentry_confirmed = close > reentry_level_prev

    entries = (capitulation_prev & reentry_confirmed).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    prev_high_arr = ind["prev_high"].shift(1).to_numpy()  # high de la barra t-1 respecto a la entrada
    prev_low_arr = ind["prev_low"].shift(1).to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_idx = -1
    target_high = np.nan
    stop_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= target_high
            hit_stop = close_arr[i] < stop_low
            time_exit = bars_held >= hold_max

            if hit_target or hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            # Los niveles de referencia son los de la barra de capitulacion (t-1 respecto a la entrada)
            th = prev_high_arr[i]
            sl = prev_low_arr[i]
            if not np.isnan(th) and not np.isnan(sl):
                in_position = True
                entry_idx = i
                target_high = th
                stop_low = sl
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    return entries, exits