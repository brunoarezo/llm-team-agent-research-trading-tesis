import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_comp": (8, 25, "int"),
    "comp_frac": (0.15, 0.55, "float"),
    "break_atr": (0.1, 0.5, "float"),
    "target_atr": (1.0, 3.5, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def indicators(df, n_comp, comp_frac, break_atr, target_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = _atr(df, 14)

    comp_high = high.rolling(n_comp).max()
    comp_low = low.rolling(n_comp).min()
    comp_range = comp_high - comp_low

    # rango de las 100 barras previas a la ventana de compresión,
    # es decir, excluyendo las n_comp barras actuales (solo info pasada)
    prev_high = high.shift(n_comp).rolling(100).max()
    prev_low = low.shift(n_comp).rolling(100).min()
    prev_range = prev_high - prev_low

    comp_ratio = comp_range / prev_range

    breakout_level = comp_high.shift(1)
    displacement = (close - breakout_level) / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["comp_high"] = comp_high
    out["comp_low"] = comp_low
    out["comp_range"] = comp_range
    out["prev_range"] = prev_range
    out["comp_ratio"] = comp_ratio
    out["breakout_level"] = breakout_level
    out["displacement"] = displacement
    return out


def generate_signals(df, n_comp, comp_frac, break_atr, target_atr):
    ind = indicators(df, n_comp, comp_frac, break_atr, target_atr)

    close = df["close"]
    atr = ind["atr"]
    comp_high_prev = ind["comp_high"].shift(1)
    comp_ratio_prev = ind["comp_ratio"].shift(1)
    displacement = ind["displacement"]

    valid = atr.notna() & comp_ratio_prev.notna() & comp_high_prev.notna()

    is_compressed = comp_ratio_prev < comp_frac
    is_breakout = displacement >= break_atr

    entries_raw = valid & is_compressed & is_breakout
    entries = entries_raw.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    comp_high_arr = comp_high_prev.to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    fail_level = np.nan
    target_price = np.nan

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            price = close_arr[i]
            exit_now = False

            if not np.isnan(fail_level) and price < fail_level:
                exit_now = True
            elif not np.isnan(target_price) and price >= target_price:
                exit_now = True
            elif bars_held >= 12:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                fail_level = np.nan
                target_price = np.nan
            else:
                # no se pueden tomar nuevas entradas mientras hay posición
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            fail_level = comp_high_arr[i]
            a = atr_arr[i]
            target_price = entry_price + target_atr * a if not np.isnan(a) else np.nan

    exits = pd.Series(exits_arr, index=df.index)

    # evitar entradas en barras donde ya había posición abierta (se filtra arriba
    # dentro del bucle vía 'continue', pero entries debe reflejar solo las usadas)
    final_entries = np.zeros(n, dtype=bool)
    in_position = False
    entry_idx = -1
    fail_level = np.nan
    target_price = np.nan
    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            price = close_arr[i]
            exit_now = False
            if not np.isnan(fail_level) and price < fail_level:
                exit_now = True
            elif not np.isnan(target_price) and price >= target_price:
                exit_now = True
            elif bars_held >= 12:
                exit_now = True
            if exit_now:
                in_position = False
                entry_idx = -1
                fail_level = np.nan
                target_price = np.nan
            continue
        if entries_arr[i]:
            final_entries[i] = True
            in_position = True
            entry_idx = i
            fail_level = comp_high_arr[i]
            a = atr_arr[i]
            target_price = close_arr[i] + target_atr * a if not np.isnan(a) else np.nan

    entries = pd.Series(final_entries, index=df.index).astype(bool)
    exits = exits.astype(bool)

    return entries, exits