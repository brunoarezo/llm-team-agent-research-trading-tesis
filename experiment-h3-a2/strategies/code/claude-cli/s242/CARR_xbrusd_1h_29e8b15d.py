import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "act_mult": (0.4, 1.2, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_mult": (1.0, 4.0, "float"),
}


def indicators(df, hora_entrada, act_mult, ma_n, hold_bars, stop_mult):
    close = df["close"]
    volume = df["volume"]

    act_n = 5  # ventana corta fija para medir actividad reciente de tics

    vol_recent = volume.rolling(act_n, min_periods=act_n).mean()
    vol_base = volume.rolling(100, min_periods=100).mean()
    activity_ratio = vol_recent / vol_base

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    prev_ma = ma.shift(1)
    structure_ok = prev_close > prev_ma

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - close.shift(1)).abs(),
        (df["low"] - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    is_entry_hour = df.index.hour == hora_entrada

    out = pd.DataFrame(index=df.index)
    out["activity_ratio"] = activity_ratio
    out["ma"] = ma
    out["structure_ok"] = structure_ok.astype(float)
    out["atr"] = atr
    out["is_entry_hour"] = is_entry_hour.astype(float)
    return out


def generate_signals(df, hora_entrada, act_mult, ma_n, hold_bars, stop_mult):
    ind = indicators(df, hora_entrada, act_mult, ma_n, hold_bars, stop_mult)
    close = df["close"]

    contained_activity = ind["activity_ratio"] < act_mult
    structure_ok = ind["structure_ok"] > 0.5
    is_entry_hour = ind["is_entry_hour"] > 0.5

    entries = is_entry_hour & contained_activity & structure_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    atr = ind["atr"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        stop_level = entry_price - stop_mult * entry_atr if not np.isnan(entry_atr) else -np.inf

        exit_idx = None
        time_exit = i + hold_bars
        limit = min(time_exit, n - 1)

        for j in range(i + 1, limit + 1):
            if close_vals[j] <= stop_level:
                exit_idx = j
                break

        if exit_idx is None:
            exit_idx = min(time_exit, n - 1)

        exits.iloc[exit_idx] = True

    return entries, exits