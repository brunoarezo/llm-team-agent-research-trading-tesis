import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (60, 400, "int"),
    "vol_lookback_div": (2, 8, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_cap": (0.8, 2.0, "float"),
}


def indicators(df_a, df_b, ma_long, vol_lookback_div, z_entry, z_exit, vol_cap):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = (log_a - log_b).reindex(df_a.index)

    m = r.rolling(ma_long, min_periods=ma_long).mean()
    resid = r - m
    s = resid.rolling(ma_long, min_periods=ma_long).std()

    z = (r - m) / s

    vol_short_win = max(2, ma_long // vol_lookback_div)
    vol_short = r.rolling(vol_short_win, min_periods=vol_short_win).std()
    vol_long = r.rolling(ma_long, min_periods=ma_long).std()
    vol_ratio = vol_short / vol_long

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["m"] = m
    out["resid"] = resid
    out["s"] = s
    out["z"] = z
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ratio < vol_cap

    return out


def generate_signals(df_a, df_b, ma_long, vol_lookback_div, z_entry, z_exit, vol_cap):
    ind = indicators(df_a, df_b, ma_long, vol_lookback_div, z_entry, z_exit, vol_cap)

    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)
    valid = z.notna() & vol_ok

    long_entry_raw = valid & (z < -z_entry)
    short_entry_raw = valid & (z > z_entry)

    exit_cond = z.notna() & (z.abs() < z_exit)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread

    long_entry_arr = long_entry_raw.to_numpy()
    short_entry_arr = short_entry_raw.to_numpy()
    exit_arr = exit_cond.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_entry_arr[i]:
                el[i] = True
                position = 1
            elif short_entry_arr[i]:
                ec[i] = True
                position = -1
        elif position == 1:
            if exit_arr[i]:
                sl[i] = True
                position = 0
        elif position == -1:
            if exit_arr[i]:
                sc[i] = True
                position = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto