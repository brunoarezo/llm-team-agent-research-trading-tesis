import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "diurnal_bars": (5, 14, "int"),
    "atr_n": (5, 40, "int"),
    "min_move": (0.1, 1.5, "float"),
    "div_min": (0.1, 1.5, "float"),
    "hold_bars": (4, 16, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df_a, df_b, diurnal_bars, atr_n, min_move, div_min, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    atr_a = _atr(df_a, atr_n)
    atr_b = _atr(df_b, atr_n)

    ret_a = np.log(close_a / close_a.shift(diurnal_bars))
    ret_b = np.log(close_b / close_b.shift(diurnal_bars))

    atr_rel_a = atr_a / close_a
    atr_rel_b = atr_b / close_b

    z_a = ret_a / atr_rel_a.replace(0, np.nan)
    z_b = ret_b / atr_rel_b.replace(0, np.nan)

    divergence = z_b - z_a

    out = pd.DataFrame(index=df_a.index)
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["divergence"] = divergence
    return out


def generate_signals(df_a, df_b, diurnal_bars, atr_n, min_move, div_min, hold_bars):
    ind = indicators(df_a, df_b, diurnal_bars, atr_n, min_move, div_min, hold_bars)

    z_a = ind["z_a"]
    divergence = ind["divergence"]

    valid = z_a.notna() & divergence.notna()

    long_cond = valid & (z_a < -min_move) & (divergence > div_min)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    in_position = False
    bars_since_entry = 0

    long_cond_arr = long_cond.to_numpy()

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars:
                exits_long.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if long_cond_arr[i]:
                entries_long.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    # No hay señales de spread corto en esta estrategia (solo se opera el largo
    # del spread oro-plata cuando hay divergencia de liquidación idiosincrática).
    return entries_long, exits_long, entries_short, exits_short