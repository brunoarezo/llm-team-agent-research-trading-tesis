import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "comp_n": (10, 60, "int"),
    "comp_ratio": (1.0, 5.0, "float"),
    "atr_n": (10, 60, "int"),
    "trail_atr": (1.0, 4.0, "float"),
    "max_hold": (20, 100, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, break_n, comp_n, comp_ratio, atr_n, trail_atr, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = _atr(df, atr_n)

    # Máximo de cierres de las últimas break_n barras, SIN incluir la actual
    rolling_close_max = close.shift(1).rolling(window=break_n, min_periods=break_n).max()

    # Compresión previa a la barra actual: ventana de comp_n barras
    # terminando en la barra anterior a la actual (no incluye la de ruptura)
    comp_high = high.shift(1).rolling(window=comp_n, min_periods=comp_n).max()
    comp_low = low.shift(1).rolling(window=comp_n, min_periods=comp_n).min()
    comp_range = comp_high - comp_low
    comp_ratio_val = comp_range / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_close_max"] = rolling_close_max
    out["comp_range"] = comp_range
    out["comp_ratio_val"] = comp_ratio_val
    out["close"] = close
    return out


def generate_signals(df, break_n, comp_n, comp_ratio, atr_n, trail_atr, max_hold):
    ind = indicators(df, break_n, comp_n, comp_ratio, atr_n, trail_atr, max_hold)
    close = df["close"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_breakout = close >= ind["rolling_close_max"]
    is_compressed = ind["comp_ratio_val"] < comp_ratio

    valid = is_breakout & is_compressed & ind["rolling_close_max"].notna() & ind["comp_ratio_val"].notna() & atr.notna()

    in_position = False
    entry_idx = -1
    highest_close_since_entry = -np.inf

    close_arr = close.values
    atr_arr = atr.values
    valid_arr = valid.values

    for i in range(n):
        if not in_position:
            if valid_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                highest_close_since_entry = close_arr[i]
        else:
            # Actualizar el máximo de cierres desde la entrada (incluye barra actual)
            if close_arr[i] > highest_close_since_entry:
                highest_close_since_entry = close_arr[i]

            bars_held = i - entry_idx
            cur_atr = atr_arr[i]
            trail_level = highest_close_since_entry - trail_atr * cur_atr if not math.isnan(cur_atr) else -np.inf

            hit_trail = close_arr[i] < trail_level
            hit_time = bars_held >= max_hold

            if hit_trail or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_close_since_entry = -np.inf

    return entries, exits