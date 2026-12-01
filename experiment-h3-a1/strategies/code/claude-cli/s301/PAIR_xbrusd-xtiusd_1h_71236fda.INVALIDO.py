import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asim_n": (3, 20, "int"),
    "vol_n": (30, 150, "int"),
    "umbral_asim": (1.0, 3.0, "float"),
    "asim_k": (1.1, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, asim_n, vol_n, umbral_asim, asim_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change(asim_n)
    ret_b = close_b.pct_change(asim_n)
    diff_ret = ret_a - ret_b

    diff_ret_1 = close_a.pct_change() - close_b.pct_change()
    vol_diff = diff_ret_1.rolling(vol_n, min_periods=vol_n).std()

    z_diff = diff_ret / vol_diff.replace(0.0, np.nan)

    prev_close_a = close_a.shift(1)
    prev_close_b = close_b.shift(1)
    tr_a = (df_a["high"] - df_a["low"]).combine(
        (df_a["high"] - prev_close_a).abs(), max
    ).combine((df_a["low"] - prev_close_a).abs(), max)
    tr_b = (df_b["high"] - df_b["low"]).combine(
        (df_b["high"] - prev_close_b).abs(), max
    ).combine((df_b["low"] - prev_close_b).abs(), max)

    atr_a = tr_a.rolling(vol_n, min_periods=vol_n).mean()
    atr_b = tr_b.rolling(vol_n, min_periods=vol_n).mean()

    range_a_norm = (df_a["high"] - df_a["low"]) / atr_a.replace(0.0, np.nan)
    range_b_norm = (df_b["high"] - df_b["low"]) / atr_b.replace(0.0, np.nan)

    asim_ratio_ba = range_b_norm / range_a_norm.replace(0.0, np.nan)
    asim_ratio_ab = range_a_norm / range_b_norm.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["diff_ret"] = diff_ret
    out["vol_diff"] = vol_diff
    out["z_diff"] = z_diff
    out["range_a_norm"] = range_a_norm
    out["range_b_norm"] = range_b_norm
    out["asim_ratio_ba"] = asim_ratio_ba
    out["asim_ratio_ab"] = asim_ratio_ab
    return out


def generate_signals(df_a, df_b, asim_n, vol_n, umbral_asim, asim_k, hold_max):
    ind = indicators(df_a, df_b, asim_n, vol_n, umbral_asim, asim_k, hold_max)

    diff_ret = ind["diff_ret"]
    z_diff = ind["z_diff"]
    asim_ratio_ba = ind["asim_ratio_ba"]
    asim_ratio_ab = ind["asim_ratio_ab"]

    valid = diff_ret.notna() & z_diff.notna() & asim_ratio_ba.notna() & asim_ratio_ab.notna()

    # A (xbrusd) cayo frente a B (xtiusd): diff_ret muy negativo -> spread A-B barato -> largo spread
    cond_long = valid & (z_diff <= -umbral_asim) & (asim_ratio_ba >= asim_k)
    # A subio frente a B: diff_ret muy positivo -> spread caro -> corto spread
    cond_short = valid & (z_diff >= umbral_asim) & (asim_ratio_ab >= asim_k)

    entradas_largo = cond_long & (~cond_short)
    entradas_corto = cond_short & (~cond_long)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    idx = df_a.index
    diff_vals = diff_ret.values
    entry_long_vals = entradas_largo.values
    entry_short_vals = entradas_corto.values

    in_long = False
    in_short = False
    bars_since_entry = 0
    prev_sign = 0.0

    for i in range(n):
        d = diff_vals[i]
        d_sign = 0.0
        if not np.isnan(d):
            if d > 0:
                d_sign = 1.0
            elif d < 0:
                d_sign = -1.0

        if in_long:
            bars_since_entry += 1
            crossed = (not np.isnan(d)) and (d_sign >= 0) and (prev_sign < 0)
            timed_out = bars_since_entry >= hold_max
            if crossed or timed_out:
                salidas_largo.iloc[i] = True
                in_long = False
        elif in_short:
            bars_since_entry += 1
            crossed = (not np.isnan(d)) and (d_sign <= 0) and (prev_sign > 0)
            timed_out = bars_since_entry >= hold_max
            if crossed or timed_out:
                salidas_corto.iloc[i] = True
                in_short = False

        if not in_long and not in_short:
            if entry_long_vals[i]:
                in_long = True
                bars_since_entry = 0
            elif entry_short_vals[i]:
                in_short = True
                bars_since_entry = 0

        if not np.isnan(d):
            prev_sign = d_sign

    entradas_largo = entradas_largo & (~entradas_corto)
    entradas_corto = entradas_corto & (~entradas_largo)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto