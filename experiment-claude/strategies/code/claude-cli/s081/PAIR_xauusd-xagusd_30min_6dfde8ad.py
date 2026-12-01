import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_k": (1.0, 3.0, "float"),
    "exit_frac": (0.2, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, entry_k, exit_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    std_a = r_a.rolling(lookback).std()
    std_b = r_b.rolling(lookback).std()
    beta = std_b / std_a

    d = r_b - beta * r_a
    d_std = d.rolling(lookback).std()

    upper_threshold = entry_k * d_std
    lower_threshold = -entry_k * d_std

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "beta": beta,
            "d": d,
            "d_std": d_std,
            "upper_threshold": upper_threshold,
            "lower_threshold": lower_threshold,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_k, exit_frac, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_k, exit_frac, hold_max)
    idx = ind.index
    d_vals = ind["d"].values
    std_vals = ind["d_std"].values
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0          # 0 = plano, 1 = largo spread (compra A/xauusd, vende B/xagusd), -1 = corto spread
    entry_i = -1
    entry_dislocation = 0.0
    cum_since_entry = 0.0

    for i in range(n):
        di = d_vals[i]
        si = std_vals[i]

        if np.isnan(di) or np.isnan(si) or si <= 0:
            continue

        if position == 0:
            threshold = entry_k * si
            if di < -threshold:
                # plata cae en exceso frente al oro -> largo xagusd, corto xauusd => corto spread
                position = -1
                entry_i = i
                entry_dislocation = -di  # magnitud positiva
                cum_since_entry = 0.0
                entries_short.iloc[i] = True
            elif di > threshold:
                # plata sube en exceso frente al oro -> corto xagusd, largo xauusd => largo spread
                position = 1
                entry_i = i
                entry_dislocation = di  # magnitud positiva
                cum_since_entry = 0.0
                entries_long.iloc[i] = True
        else:
            bars_held = i - entry_i
            if bars_held > 0:
                cum_since_entry += di

            reverted = False
            if position == -1:
                if cum_since_entry >= exit_frac * entry_dislocation:
                    reverted = True
            else:
                if cum_since_entry <= -exit_frac * entry_dislocation:
                    reverted = True

            timed_out = bars_held >= hold_max

            if reverted or timed_out:
                if position == -1:
                    exits_short.iloc[i] = True
                else:
                    exits_long.iloc[i] = True
                position = 0
                entry_i = -1
                entry_dislocation = 0.0
                cum_since_entry = 0.0

    return entries_long, exits_long, entries_short, exits_short