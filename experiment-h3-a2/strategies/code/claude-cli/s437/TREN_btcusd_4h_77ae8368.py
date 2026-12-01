import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "run_len": (2, 8, "int"),
    "mom_bars": (8, 70, "int"),
    "run_cap": (0.02, 0.18, "float"),
    "hold_bars": (2, 24, "int"),
    "stop_frac": (0.01, 0.10, "float"),
}


def indicators(df, run_len, mom_bars, run_cap, hold_bars, stop_frac):
    close = df["close"]
    open_ = df["open"]

    up_bar = (close > open_).astype(int)

    # Racha de persistencia: cuántas barras consecutivas (incluyendo la actual)
    # cerraron por encima de su apertura.
    streak = up_bar.copy().astype(float)
    grp = (up_bar == 0).cumsum()
    streak = up_bar.groupby(grp).cumsum()

    run_persistence_ok = (streak >= run_len).astype(int)

    # Confirmación de momentum de mayor plazo
    close_shifted_mom = close.shift(mom_bars)
    momentum_confirm = close - close_shifted_mom

    # Recorrido acumulado de la racha: close / close[run_len barras atrás] - 1
    close_shifted_run = close.shift(run_len)
    run_move = close / close_shifted_run - 1.0

    run_not_exhausted = (run_move < run_cap).astype(int)

    out = pd.DataFrame(index=df.index)
    out["streak"] = streak
    out["run_persistence_ok"] = run_persistence_ok
    out["momentum_confirm"] = momentum_confirm
    out["run_move"] = run_move
    out["run_not_exhausted"] = run_not_exhausted
    return out


def generate_signals(df, run_len, mom_bars, run_cap, hold_bars, stop_frac):
    close = df["close"]
    ind = indicators(df, run_len, mom_bars, run_cap, hold_bars, stop_frac)

    cond_streak = ind["streak"] >= run_len
    cond_momentum = ind["momentum_confirm"] > 0
    cond_not_exhausted = ind["run_move"] < run_cap

    raw_entry = cond_streak & cond_momentum & cond_not_exhausted
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = close_vals[i] < entry_price * (1.0 - stop_frac)
            horizon_hit = bars_held >= hold_bars
            if stop_hit or horizon_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    return entries, exits