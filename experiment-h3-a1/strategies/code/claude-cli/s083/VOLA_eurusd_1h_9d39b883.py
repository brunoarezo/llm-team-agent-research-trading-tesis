import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "range_mult": (1.3, 3.0, "float"),
    "tgt_atr": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
    "recovery_frac": (0.5, 0.9, "float"),
}


def indicators(df, atr_n, range_mult, tgt_atr, hold_max, recovery_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low
    range_median = bar_range.rolling(atr_n, min_periods=atr_n).median()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # posición del cierre dentro del rango de la barra (0=low,1=high)
    range_safe = bar_range.replace(0, np.nan)
    close_pos = (close - low) / range_safe

    is_bearish_bar = close < open_
    is_extreme_range = bar_range > (range_mult * range_median)
    is_upper_third = close_pos >= recovery_frac

    range_avg3 = bar_range.rolling(3, min_periods=3).mean()
    cooled = range_avg3 < range_median

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["range_median"] = range_median
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["is_bearish_bar"] = is_bearish_bar
    out["is_extreme_range"] = is_extreme_range
    out["is_upper_third"] = is_upper_third
    out["range_avg3"] = range_avg3
    out["cooled"] = cooled

    return out


def generate_signals(df, atr_n, range_mult, tgt_atr, hold_max, recovery_frac):
    ind = indicators(df, atr_n, range_mult, tgt_atr, hold_max, recovery_frac)

    entries = (
        ind["is_extreme_range"]
        & ind["is_bearish_bar"]
        & ind["is_upper_third"]
        & ind["range_median"].notna()
        & ind["atr"].notna()
    )
    entries = entries.fillna(False)

    close = df["close"]
    atr = ind["atr"]
    cooled = ind["cooled"].fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0
    in_position = False

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    cooled_arr = cooled.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            target_hit = (
                not np.isnan(entry_atr)
                and close_arr[i] >= entry_price + tgt_atr * entry_atr
            )
            cooled_hit = cooled_arr[i]
            hold_hit = bars_held >= hold_max

            if target_hit or cooled_hit or hold_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
                # no permitir reentrada en la misma barra de salida
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits