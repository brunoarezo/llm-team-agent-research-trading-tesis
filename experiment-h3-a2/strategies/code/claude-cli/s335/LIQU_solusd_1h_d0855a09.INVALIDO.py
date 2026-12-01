import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_sigma": (0.5, 3.5, "float"),
    "frac_cierre": (0.3, 0.8, "float"),
    "mult_vol": (1.0, 4.0, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, vol_n, k_sigma, frac_cierre, mult_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_std = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_mean_tics = volume.rolling(vol_n, min_periods=vol_n).mean()

    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_std"] = vol_std
    out["umbral_ret"] = -k_sigma * vol_std
    out["pos_cierre"] = pos_cierre
    out["vol_tics_mean"] = vol_mean_tics
    out["vol_tics_ratio"] = volume / vol_mean_tics
    return out


def generate_signals(df, vol_n, k_sigma, frac_cierre, mult_vol, hold_bars):
    ind = indicators(df, vol_n, k_sigma, frac_cierre, mult_vol, hold_bars)

    cond_caida = ind["ret"] <= ind["umbral_ret"]
    cond_cierre_fuerte = ind["pos_cierre"] >= frac_cierre
    cond_volumen = ind["vol_tics_ratio"] >= mult_vol

    valid = ind["vol_std"].notna() & ind["pos_cierre"].notna() & ind["vol_tics_ratio"].notna()

    entries_raw = cond_caida & cond_cierre_fuerte & cond_volumen & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low_vals = df["low"].to_numpy()
    close_vals = df["close"].to_numpy()
    entry_idx = np.where(entries_raw.to_numpy())[0]

    in_pos = False
    pos_end_limit = -1
    entry_low = np.nan

    for i in range(n):
        if not in_pos and i in entry_idx:
            entries.iat[i] = True
            in_pos = True
            pos_end_limit = i + hold_bars
            entry_low = low_vals[i]
            continue

        if in_pos:
            invalidado = close_vals[i] < entry_low
            fin_tiempo = i >= pos_end_limit
            if invalidado or fin_tiempo:
                exits.iat[i] = True
                in_pos = False
                pos_end_limit = -1
                entry_low = np.nan

    return entries, exits