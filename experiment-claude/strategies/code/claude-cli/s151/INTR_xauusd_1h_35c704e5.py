import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "disloc_atr": (0.3, 2.0, "float"),
    "ma_n": (20, 120, "int"),
    "hold_bars": (6, 12, "int"),
    "tp_atr": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, disloc_atr, ma_n, hold_bars, tp_atr, stop_atr):
    idx = df.index
    hour = idx.hour if hasattr(idx, "hour") else pd.Series(idx).dt.hour.values

    atr14 = _atr(df, 14)
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()
    bar_ret = df["close"] - df["open"]
    dislocation = -bar_ret / atr14  # positivo cuando la barra es bajista

    fixing_window = pd.Series(
        (hour >= 14) & (hour <= 16), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ma"] = ma
    out["bar_ret"] = bar_ret
    out["dislocation_atr"] = dislocation
    out["fixing_window"] = fixing_window.astype(float)
    out["above_ma"] = (df["close"] > ma).astype(float)
    return out


def generate_signals(df, disloc_atr, ma_n, hold_bars, tp_atr, stop_atr):
    ind = indicators(df, disloc_atr, ma_n, hold_bars, tp_atr, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    atr = ind["atr14"].values
    fixing = ind["fixing_window"].values.astype(bool)
    disloc = ind["dislocation_atr"].values
    above_ma = ind["above_ma"].values.astype(bool)

    valid = fixing & above_ma & (disloc > disloc_atr) & ~np.isnan(atr) & ~np.isnan(disloc)

    entry_idx_list = np.where(valid)[0]

    # Para evitar solapes de posiciones simultáneas, gestionamos secuencialmente.
    i = 0
    n_entries = len(entry_idx_list)
    last_exit_pos = -1
    for k in range(n_entries):
        e = entry_idx_list[k]
        if e <= last_exit_pos:
            continue
        entries.iloc[e] = True

        entry_price = close[e]
        entry_low = low[e]
        entry_atr = atr[e]
        if np.isnan(entry_atr):
            exit_pos = min(e + hold_bars, n - 1)
            exits.iloc[exit_pos] = True
            last_exit_pos = exit_pos
            continue

        tp_level = entry_price + tp_atr * entry_atr
        sl_level = entry_low - stop_atr * entry_atr

        exit_pos = None
        max_pos = min(e + hold_bars, n - 1)
        for j in range(e + 1, max_pos + 1):
            c = close[j]
            if c >= tp_level or c <= sl_level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_pos

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits