import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (10, 40, "int"),
    "comp_ratio": (0.5, 0.95, "float"),
    "comp_bars": (10, 60, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, comp_n, comp_ratio, comp_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    atr_corto = rng.rolling(comp_n, min_periods=comp_n).mean()
    atr_largo = rng.rolling(4 * comp_n, min_periods=4 * comp_n).mean()

    is_compressed = atr_corto < (comp_ratio * atr_largo)
    # Numero de barras consecutivas (incluyendo t) en estado comprimido
    grp = (~is_compressed).cumsum()
    comp_streak = is_compressed.groupby(grp).cumsum()
    # Estado de compresion "mantenido" hasta t-1: al menos comp_bars consecutivas
    comp_state_prev = (comp_streak.shift(1) >= comp_bars).fillna(False)

    prior_high = high.shift(1).rolling(comp_n, min_periods=comp_n).max()
    prior_low = low.shift(1).rolling(comp_n, min_periods=comp_n).min()

    bar_pos = (close - low) / (high - low).replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rng
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["comp_streak"] = comp_streak
    out["comp_state_prev"] = comp_state_prev.astype(float)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["bar_pos"] = bar_pos
    return out


def generate_signals(df, comp_n, comp_ratio, comp_bars, hold_max):
    ind = indicators(df, comp_n, comp_ratio, comp_bars, hold_max)

    close = df["close"]
    rng = ind["rango"]
    atr_largo = ind["atr_largo"]
    comp_state_prev = ind["comp_state_prev"].astype(bool)
    prior_high = ind["prior_high"]
    prior_low = ind["prior_low"]
    bar_pos = ind["bar_pos"]

    valid = atr_largo.notna() & prior_high.notna() & prior_low.notna() & bar_pos.notna()

    cond_breakout = close > prior_high
    cond_expand = rng > atr_largo
    cond_close_top = bar_pos > (2.0 / 3.0)

    entries = valid & comp_state_prev & cond_breakout & cond_expand & cond_close_top
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    # Condicion de "compresion vuelve" sostenida 2 barras: rango < comp_ratio*atr_largo
    compressed_now = (rng < (comp_ratio * atr_largo)).fillna(False)

    in_position = False
    entry_idx = -1
    weak_compress_streak = 0

    entries_arr = entries.values
    close_arr = close.values
    low_vals = df["low"].values
    compressed_arr = compressed_now.values
    exits_arr = np.zeros(n, dtype=bool)

    # Precalcular min(low) de las ultimas comp_n barras hasta t (para condicion de salida por ruptura fallida)
    rolling_min_low = df["low"].rolling(comp_n, min_periods=comp_n).min().values

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            failed_breakout = close_arr[t] < rolling_min_low[t] if not np.isnan(rolling_min_low[t]) else False

            if compressed_arr[t]:
                weak_compress_streak += 1
            else:
                weak_compress_streak = 0

            exhausted = weak_compress_streak >= 2
            timed_out = bars_held >= hold_max

            if failed_breakout or exhausted or timed_out:
                exits_arr[t] = True
                in_position = False
                entry_idx = -1
                weak_compress_streak = 0
                continue

        if not in_position and entries_arr[t]:
            in_position = True
            entry_idx = t
            weak_compress_streak = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits