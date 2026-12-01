import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (2, 12, "int"),
    "vol_window": (10, 80, "int"),
    "d_entry": (0.5, 3.5, "float"),
    "hold_max": (4, 48, "int"),
}


def _normalized_returns(df, lookback, vol_window):
    ret = np.log(df["close"] / df["close"].shift(lookback))
    bar_ret = np.log(df["close"] / df["close"].shift(1))
    vol = bar_ret.rolling(vol_window, min_periods=vol_window).std()
    rn = ret / vol
    return rn.replace([np.inf, -np.inf], np.nan)


def indicators(df_a, df_b, lookback, vol_window, d_entry, hold_max):
    rn_a = _normalized_returns(df_a, lookback, vol_window)
    rn_b = _normalized_returns(df_b, lookback, vol_window)

    d = rn_a - rn_b

    vol_med_a = df_a["volume"].shift(1).rolling(vol_window, min_periods=vol_window).median()
    vol_med_b = df_b["volume"].shift(1).rolling(vol_window, min_periods=vol_window).median()
    active_a = df_a["volume"].shift(1) > vol_med_a
    active_b = df_b["volume"].shift(1) > vol_med_b
    active = active_a & active_b

    out = pd.DataFrame(index=df_a.index)
    out["rn_a"] = rn_a
    out["rn_b"] = rn_b
    out["d"] = d
    out["active"] = active
    out["d_entry_level"] = d_entry
    return out


def generate_signals(df_a, df_b, lookback, vol_window, d_entry, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_window, d_entry, hold_max)
    d = ind["d"]
    active = ind["active"]

    valid = d.notna()

    cheap = valid & active & (d < -d_entry)   # largo spread: comprar A, vender B
    expensive = valid & active & (d > d_entry)  # corto spread: vender A, comprar B

    d_prev = d.shift(1)
    sign_change = valid & d_prev.notna() & (np.sign(d) != np.sign(d_prev)) & (np.sign(d) != 0)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    sign_change_arr = sign_change.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if sign_change_arr[i] or bars_in_pos >= hold_max:
                sl[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if sign_change_arr[i] or bars_in_pos >= hold_max:
                sc[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if cheap_arr[i]:
                el[i] = True
                in_long = True
                bars_in_pos = 0
            elif expensive_arr[i]:
                ec[i] = True
                in_short = True
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto