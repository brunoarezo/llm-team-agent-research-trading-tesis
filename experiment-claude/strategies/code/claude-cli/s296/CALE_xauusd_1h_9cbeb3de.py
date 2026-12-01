import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (5, 9, "int"),
    "hold_bars": (2, 8, "int"),
    "atr_n": (10, 30, "int"),
    "vol_min": (0.30, 0.80, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_entrada, hold_bars, atr_n, vol_min):
    atr = _atr(df, atr_n)
    vol_ratio = atr / df["close"]

    # Percentil expansivo de vol_ratio usando solo información pasada (barra cerrada anterior).
    vol_ratio_shifted = vol_ratio.shift(1)
    vol_pct_rank = vol_ratio_shifted.expanding(min_periods=atr_n + 1).apply(
        lambda x: (x < x[-1]).mean() if len(x) > 0 else np.nan, raw=True
    )

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_ratio"] = vol_ratio
    out["vol_pct_rank"] = vol_pct_rank
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, hora_entrada, hold_bars, atr_n, vol_min):
    ind = indicators(df, hora_entrada, hold_bars, atr_n, vol_min)

    hour = df.index.hour
    is_entry_hour = (hour == hora_entrada)

    vol_ok = ind["vol_pct_rank"] >= vol_min

    entries = pd.Series(is_entry_hour, index=df.index) & vol_ok.fillna(False)
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(n, dtype=bool)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits_arr[exit_positions[valid]] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits