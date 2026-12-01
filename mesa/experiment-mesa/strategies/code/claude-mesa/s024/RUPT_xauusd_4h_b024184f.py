import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v_frac": (0.5, 1.3, "float"),
    "buf_atr": (0.15, 0.6, "float"),
    "k": (3, 8, "int"),
}


def indicators(df, v_frac, buf_atr, k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    hour = pd.Series(df.index.hour, index=df.index)

    # Mediana de volumen de las 20 barras ANTERIORES con la MISMA hora de broker
    med_h = pd.Series(np.nan, index=df.index, dtype=float)
    for h in hour.unique():
        mask = (hour == h).values
        vol_h = volume[mask]
        med_h_h = vol_h.shift(1).rolling(20, min_periods=20).median()
        med_h.loc[mask] = med_h_h.values

    # z_i = volumen[i] / mediana de volumen de SU PROPIA hora
    z = volume / med_h

    # Bloque B: k barras cerradas inmediatamente anteriores a t
    z_prev = z.shift(1)
    block_med_z = z_prev.rolling(k, min_periods=k).median()

    high_prev = high.shift(1)
    H = high_prev.rolling(k, min_periods=k).max()

    rng_frac = (high - low) / close
    A = rng_frac.shift(1).rolling(100, min_periods=100).mean()

    threshold = H * (1.0 + buf_atr * A)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["med_h"] = med_h
    out["z"] = z
    out["block_med_z"] = block_med_z
    out["H"] = H
    out["A"] = A
    out["threshold"] = threshold
    return out


def generate_signals(df, v_frac, buf_atr, k):
    ind = indicators(df, v_frac, buf_atr, k)
    close = df["close"]

    eligible_hour = ind["hour"].isin([12, 16, 20])
    breakout = close > ind["threshold"]
    drought = ind["block_med_z"] < v_frac
    valid = ind["threshold"].notna() & ind["block_med_z"].notna()

    raw_entry = (eligible_hour & breakout & drought & valid).values

    hour_vals = ind["hour"].values
    close_vals = close.values
    H_vals = ind["H"].values

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    entry_level = 0.0
    entry_idx = -1

    for i in range(n):
        if pending_exit:
            exits_arr[i] = True
            in_position = False
            pending_exit = False
            entry_level = 0.0
            entry_idx = -1
            continue

        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_level = H_vals[i]
                entry_idx = i
        else:
            if i > entry_idx:
                time_exit = (i - entry_idx) >= 6
                break_exit = close_vals[i] < entry_level
                if time_exit or break_exit:
                    if hour_vals[i] == 0:
                        pending_exit = True
                    else:
                        exits_arr[i] = True
                        in_position = False
                        entry_level = 0.0
                        entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits