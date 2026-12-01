import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (3, 19, "int"),
    "tol": (0.0, 0.015, "float"),
    "hold_max": (8, 26, "int"),
    "w_stop": (3, 12, "int"),
}


def indicators(df, n_break, tol, hold_max, w_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Maximo de high de las n_break barras ANTERIORES (excluye la barra actual)
    roll_high_prev = high.shift(1).rolling(window=n_break, min_periods=n_break).max()
    level_with_tol = roll_high_prev * (1.0 + tol)

    # Minimo de low de las w_stop barras ANTERIORES (excluye la barra actual)
    roll_low_prev = low.shift(1).rolling(window=w_stop, min_periods=w_stop).min()

    breakout_cond = close > level_with_tol

    out = pd.DataFrame(index=df.index)
    out["roll_high_prev"] = roll_high_prev
    out["level_with_tol"] = level_with_tol
    out["roll_low_prev"] = roll_low_prev
    out["breakout_cond"] = breakout_cond.astype(float)
    return out


def generate_signals(df, n_break, tol, hold_max, w_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    roll_high_prev = high.shift(1).rolling(window=n_break, min_periods=n_break).max()
    level_with_tol = roll_high_prev * (1.0 + tol)
    breakout_cond = close > level_with_tol

    # Condicion de la barra anterior era falsa (shift(1) de la propia condicion de ruptura)
    breakout_cond_prev = breakout_cond.shift(1)
    first_breakout = breakout_cond & (~breakout_cond_prev.fillna(False))

    roll_low_prev = low.shift(1).rolling(window=w_stop, min_periods=w_stop).min()
    stop_cond = close < roll_low_prev

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    fb = first_breakout.values
    sc = stop_cond.values
    valid_level = ~level_with_tol.isna().values
    valid_stop = ~roll_low_prev.isna().values

    for t in range(n):
        if not in_position:
            if valid_level[t] and bool(fb[t]):
                entries.iloc[t] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_now = False
            if valid_stop[t] and bool(sc[t]):
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True
            if exit_now:
                exits.iloc[t] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits