import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rng_win": (5, 40, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "ma_n": (10, 100, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, rng_win, exp_mult, close_pos, ma_n, hold_max):
    rng = df["high"] - df["low"]
    avg_rng = rng.rolling(rng_win, min_periods=rng_win).mean()
    close_position = (df["close"] - df["low"]) / rng.replace(0, np.nan)
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    expansion_bar = (
        (rng > exp_mult * avg_rng)
        & (close_position > close_pos)
        & (df["close"] > df["close"].shift(1))
    )

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_rng
    out["close_position"] = close_position
    out["ma"] = ma
    out["expansion_bar"] = expansion_bar
    out["expansion_low"] = df["low"].where(expansion_bar)
    return out


def generate_signals(df, rng_win, exp_mult, close_pos, ma_n, hold_max):
    ind = indicators(df, rng_win, exp_mult, close_pos, ma_n, hold_max)

    trend_ok = df["close"] > ind["ma"]
    setup = ind["expansion_bar"] & trend_ok

    # Entrar en la apertura de la barra siguiente al cierre de expansión.
    entries = setup.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    exp_low_at_entry = np.nan
    bars_in_trade = 0
    in_position = False

    close_vals = df["close"].values
    low_vals_expansion = ind["expansion_low"].values
    entries_vals = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                bars_in_trade = 0
                # La barra de expansión es la anterior a la señal (i-1),
                # ya que entries está desplazada una barra.
                exp_low_at_entry = low_vals_expansion[i - 1] if i - 1 >= 0 else np.nan
        else:
            bars_in_trade += 1
            fail_exit = (not np.isnan(exp_low_at_entry)) and (close_vals[i] < exp_low_at_entry)
            time_exit = bars_in_trade >= hold_max
            if fail_exit or time_exit:
                exits_arr[i] = True
                in_position = False
                exp_low_at_entry = np.nan
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries.astype(bool), exits.astype(bool)