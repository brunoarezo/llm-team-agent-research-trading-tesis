import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_tics": (10, 80, "int"),
    "mult_tics": (1.3, 4.0, "float"),
    "lookback": (5, 60, "int"),
    "umbral_desvio": (0.5, 3.0, "float"),
    "hold_bars": (4, 96, "int"),
}


def _rel_return(df_a, df_b, lookback):
    ret_a = df_a["close"].pct_change(lookback)
    ret_b = df_b["close"].pct_change(lookback)
    return ret_a - ret_b


def _tick_burst(df, ventana_tics):
    vol = df["volume"]
    mediana = vol.rolling(ventana_tics, min_periods=ventana_tics).median()
    ratio = vol / mediana
    return ratio


def indicators(df_a, df_b, ventana_tics, mult_tics, lookback, umbral_desvio, hold_bars):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    ratio_a = _tick_burst(df_a, ventana_tics)
    ratio_b = _tick_burst(df_b, ventana_tics)

    rel_ret = _rel_return(df_a, df_b, lookback)
    rel_std = rel_ret.rolling(ventana_tics, min_periods=ventana_tics).std()
    rel_z = rel_ret / rel_std.replace(0, np.nan)

    burst_a_only = (ratio_a > mult_tics) & (ratio_b <= mult_tics)
    burst_b_only = (ratio_b > mult_tics) & (ratio_a <= mult_tics)

    out = pd.DataFrame(index=idx)
    out["ratio_tics_a"] = ratio_a
    out["ratio_tics_b"] = ratio_b
    out["rel_return"] = rel_ret
    out["rel_return_std"] = rel_std
    out["rel_return_z"] = rel_z
    out["burst_a_only"] = burst_a_only
    out["burst_b_only"] = burst_b_only
    return out


def generate_signals(df_a, df_b, ventana_tics, mult_tics, lookback, umbral_desvio, hold_bars):
    ind = indicators(df_a, df_b, ventana_tics, mult_tics, lookback, umbral_desvio, hold_bars)
    idx = ind.index

    rel_z = ind["rel_return_z"]
    rel_ret = ind["rel_return"]
    burst_a_only = ind["burst_a_only"]
    burst_b_only = ind["burst_b_only"]

    valid = rel_z.notna()

    # Spread barato (largo): adausd cae relativamente fuerte y es adausd quien
    # recibe la rafaga de tics propia (liquidacion en esa pata).
    raw_long_entry = valid & burst_a_only & (rel_z < -umbral_desvio)
    # Spread caro (corto): condicion simetrica con xrpusd recibiendo la rafaga.
    raw_short_entry = valid & burst_b_only & (rel_z > umbral_desvio)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    rel_ret_arr = rel_ret.to_numpy()
    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    entry_level = np.nan

    for i in range(n):
        r = rel_ret_arr[i]
        r_is_nan = math.isnan(r) if r is not None else True

        if position == 1:
            bars_held = i - entry_bar
            cumulative = r - entry_level if not r_is_nan else np.nan
            crossed_zero = (not r_is_nan) and (not math.isnan(entry_level)) and (cumulative >= 0)
            if crossed_zero or bars_held >= hold_bars:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar = -1
                entry_level = np.nan
        elif position == -1:
            bars_held = i - entry_bar
            cumulative = r - entry_level if not r_is_nan else np.nan
            crossed_zero = (not r_is_nan) and (not math.isnan(entry_level)) and (cumulative <= 0)
            if crossed_zero or bars_held >= hold_bars:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar = -1
                entry_level = np.nan

        if position == 0:
            if raw_long_arr[i]:
                entradas_largo.iloc[i] = True
                position = 1
                entry_bar = i
                entry_level = r if not r_is_nan else np.nan
            elif raw_short_arr[i]:
                entradas_corto.iloc[i] = True
                position = -1
                entry_bar = i
                entry_level = r if not r_is_nan else np.nan

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto