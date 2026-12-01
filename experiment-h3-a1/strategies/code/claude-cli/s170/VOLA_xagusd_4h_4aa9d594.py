import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "ma_n": (10, 60, "int"),
    "eff_max": (0.05, 0.35, "float"),
    "eff_exit": (0.30, 0.65, "float"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, n, ma_n, eff_max, eff_exit, max_hold):
    displacement = (df["close"] - df["close"].shift(n)).abs()
    range_sum = (df["high"] - df["low"]).rolling(window=n, min_periods=n).sum()
    range_sum_safe = range_sum.replace(0, np.nan)
    eff = (displacement / range_sum_safe).clip(lower=0.0, upper=1.0)
    ma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["displacement"] = displacement
    out["range_sum"] = range_sum
    out["eff"] = eff
    out["ma"] = ma
    return out


def generate_signals(df, n, ma_n, eff_max, eff_exit, max_hold):
    ind = indicators(df, n, ma_n, eff_max, eff_exit, max_hold)
    eff = ind["eff"]
    ma = ind["ma"]
    close = df["close"]

    entries = ((eff < eff_max) & (close < ma) & eff.notna() & ma.notna())
    entries = entries.fillna(False).astype(bool)

    exit_ma = (close > ma) & ma.notna()
    exit_eff = (eff > eff_exit) & eff.notna()

    n_bars = len(df)
    positions = np.arange(n_bars)
    entries_arr = entries.to_numpy()
    entry_positions = np.where(entries_arr, positions, -1)
    last_entry_pos = pd.Series(entry_positions, index=df.index).replace(-1, np.nan).ffill()
    bars_since_entry = pd.Series(positions, index=df.index, dtype=float) - last_entry_pos
    exit_hold = (bars_since_entry >= max_hold) & bars_since_entry.notna()

    exits = (exit_ma | exit_eff | exit_hold)
    exits = exits.fillna(False).astype(bool)

    return entries, exits