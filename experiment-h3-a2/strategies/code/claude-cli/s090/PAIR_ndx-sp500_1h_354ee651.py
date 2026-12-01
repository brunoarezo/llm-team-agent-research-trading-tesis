import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "umbral_act": (1.0, 3.0, "float"),
    "hold_bars": (2, 30, "int"),
    "exit_ret": (0.001, 0.02, "float"),
}


def indicators(df_a, df_b, lookback, umbral_act, hold_bars, exit_ret):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    ret_rel = ret_a - ret_b

    total_vol = vol_a + vol_b
    r = vol_a / total_vol.replace(0, np.nan)

    r_mean = r.rolling(lookback, min_periods=lookback).mean()
    r_std = r.rolling(lookback, min_periods=lookback).std()
    z_r = (r - r_mean) / r_std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ret_rel"] = ret_rel
    out["r"] = r
    out["r_mean"] = r_mean
    out["r_std"] = r_std
    out["z_r"] = z_r
    return out


def generate_signals(df_a, df_b, lookback, umbral_act, hold_bars, exit_ret):
    ind = indicators(df_a, df_b, lookback, umbral_act, hold_bars, exit_ret)
    z_r = ind["z_r"]
    ret_rel = ind["ret_rel"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z_r.notna() & ret_rel.notna()
    cond_activo = valid & (z_r > umbral_act)

    raw_long_entry = cond_activo & (ret_rel < 0)
    raw_short_entry = cond_activo & (ret_rel > 0)

    z_r_vals = z_r.values
    ret_rel_vals = ret_rel.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    cum_ret_rel = 0.0

    for i in range(n):
        if position == 0:
            if raw_long_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
                cum_ret_rel = 0.0
            elif raw_short_vals[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0
                cum_ret_rel = 0.0
        else:
            bars_in_pos += 1
            rr = ret_rel_vals[i]
            if not math.isnan(rr):
                cum_ret_rel += rr

            do_exit = False
            if bars_in_pos >= hold_bars:
                do_exit = True
            else:
                if position == 1 and cum_ret_rel > exit_ret:
                    do_exit = True
                elif position == -1 and cum_ret_rel < -exit_ret:
                    do_exit = True

            if do_exit:
                if position == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                position = 0
                bars_in_pos = 0
                cum_ret_rel = 0.0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto