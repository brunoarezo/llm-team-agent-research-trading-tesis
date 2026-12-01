import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "h_sett": (17, 23, "int"),
    "sett_h": (1, 4, "int"),
    "z_in": (0.5, 3.0, "float"),
    "vol_cap": (0.5, 0.95, "float"),
    "hold_h": (4, 10, "int"),
}


def _atr(df, n=24):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, h_sett, sett_h, z_in, vol_cap, hold_h):
    close = df["close"]
    atr24 = _atr(df, 24)

    is_sett_bar = (df.index.hour == h_sett)

    close_before = close.shift(sett_h)
    r_sett = close / close_before - 1.0

    vol_ratio = atr24 / close
    z = r_sett / vol_ratio.replace(0, np.nan)

    # percentil de vol_ratio sobre las ultimas 500 barras, solo pasado
    vol_pct = vol_ratio.rolling(500, min_periods=50).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr24
    out["is_sett_bar"] = is_sett_bar
    out["close_before_sett"] = close_before
    out["r_sett"] = r_sett
    out["vol_ratio"] = vol_ratio
    out["z"] = z
    out["vol_pct"] = vol_pct
    return out


def generate_signals(df, h_sett, sett_h, z_in, vol_cap, hold_h):
    close = df["close"]
    n = len(df)
    ind = indicators(df, h_sett, sett_h, z_in, vol_cap, hold_h)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_sett_bar = ind["is_sett_bar"].to_numpy()
    z = ind["z"].to_numpy()
    vol_pct = ind["vol_pct"].to_numpy()
    close_before = ind["close_before_sett"].to_numpy()
    atr24 = ind["atr24"].to_numpy()
    close_arr = close.to_numpy()

    entry_cond = (
        is_sett_bar
        & (z < -z_in)
        & (vol_pct <= vol_cap)
        & ~np.isnan(z)
        & ~np.isnan(vol_pct)
    )

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    recover_level = np.nan
    stop_level = np.nan
    k_atr = 3.0  # fijo: no es parametro libre porque no cambia entradas, solo el stop

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                recover_level = close_before[i]
                atr_at_entry = atr24[i]
                stop_level = entry_price - k_atr * atr_at_entry if not np.isnan(atr_at_entry) else -np.inf
        else:
            bars_held = i - entry_idx
            hit_recover = (not np.isnan(recover_level)) and (close_arr[i] >= recover_level)
            hit_stop = close_arr[i] < stop_level
            hit_horizon = bars_held >= hold_h
            if hit_recover or hit_stop or hit_horizon:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                recover_level = np.nan
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits