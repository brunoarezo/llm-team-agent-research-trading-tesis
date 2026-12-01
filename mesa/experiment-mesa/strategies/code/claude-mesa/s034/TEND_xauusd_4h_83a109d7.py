import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_D": (0.018, 0.04, "float"),
    "hold_min": (8, 16, "int"),
    "banda_muerta_factor": (1.5, 2.5, "float"),
}


def indicators(df, umbral_D, hold_min, banda_muerta_factor):
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    up = (close > open_).astype(float)
    up_vol = np.where(close > open_, volume, 0.0)
    up_vol = pd.Series(up_vol, index=df.index)

    window = 12
    C = up.rolling(window, min_periods=window).mean()
    vol_sum = volume.rolling(window, min_periods=window).sum()
    up_vol_sum = up_vol.rolling(window, min_periods=window).sum()
    F = up_vol_sum / vol_sum.replace(0.0, np.nan)
    D = F - C

    nivel_salida = umbral_D * (1 - banda_muerta_factor)

    out = pd.DataFrame(index=df.index)
    out["C"] = C
    out["F"] = F
    out["D"] = D
    out["nivel_salida"] = nivel_salida
    return out


def generate_signals(df, umbral_D, hold_min, banda_muerta_factor):
    ind = indicators(df, umbral_D, hold_min, banda_muerta_factor)
    C = ind["C"]
    D = ind["D"]
    nivel_salida = umbral_D * (1 - banda_muerta_factor)

    hold_max = hold_min + 8

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = df.index.hour == 0

    valid = C.notna() & D.notna()
    cond_entry_raw = valid & (C >= 0.5) & (D >= umbral_D) & (~is_midnight)

    cond_entry_arr = cond_entry_raw.to_numpy()
    D_arr = D.to_numpy()
    midnight_arr = is_midnight

    in_position = False
    entry_idx = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    pending_exit = False

    for t in range(n):
        if pending_exit:
            # liquidar en esta barra (diferido porque la barra anterior candidata era 00:00)
            exits_arr[t] = True
            pending_exit = False
            in_position = False
            entry_idx = -1
            continue

        if in_position:
            elapsed = t - entry_idx
            d_val = D_arr[t]
            d_valid = not np.isnan(d_val)

            should_exit = False
            if elapsed >= hold_min:
                if elapsed >= hold_max:
                    should_exit = True
                elif d_valid and d_val < nivel_salida:
                    should_exit = True

            if should_exit:
                if midnight_arr[t]:
                    pending_exit = True
                else:
                    exits_arr[t] = True
                    in_position = False
                    entry_idx = -1
            continue

        if cond_entry_arr[t]:
            entries_arr[t] = True
            in_position = True
            entry_idx = t

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits