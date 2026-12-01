import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_largo": (500, 3000, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_lookback": (20, 80, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback_largo, z_entry, vol_mult, vol_lookback, hold_max):
    ratio = df_a["close"] / df_b["close"]

    min_p = max(2, lookback_largo // 5)
    m = ratio.rolling(lookback_largo, min_periods=min_p).mean()
    s = ratio.rolling(lookback_largo, min_periods=min_p).std()

    z = (ratio - m) / s

    vol_min_p = max(2, vol_lookback // 2)
    vol_avg_b = df_b["volume"].rolling(vol_lookback, min_periods=vol_min_p).mean()
    vol_spike_b = df_b["volume"] / vol_avg_b

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_larga"] = m
    out["desv_larga"] = s
    out["zscore"] = z
    out["volumen_xagusd"] = df_b["volume"]
    out["volumen_medio_xagusd"] = vol_avg_b
    out["pico_volumen_xagusd"] = vol_spike_b

    return out


def generate_signals(df_a, df_b, lookback_largo, z_entry, vol_mult, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, lookback_largo, z_entry, vol_mult, vol_lookback, hold_max)

    ratio = ind["ratio"]
    m = ind["media_larga"]
    z = ind["zscore"]
    vol_spike = ind["pico_volumen_xagusd"]

    valid = z.notna() & vol_spike.notna()

    caro = valid & (z > z_entry) & (vol_spike > vol_mult)
    barato = valid & (z < -z_entry) & (vol_spike > vol_mult)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    ratio_vals = ratio.values
    m_vals = m.values
    caro_vals = caro.values
    barato_vals = barato.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    prev_ratio = np.nan
    prev_m = np.nan

    for i in range(n):
        r = ratio_vals[i]
        mm = m_vals[i]
        v = valid_vals[i]

        if position != 0:
            bars_in_pos += 1

            crossed_back = False
            if not (np.isnan(prev_ratio) or np.isnan(prev_m) or np.isnan(r) or np.isnan(mm)):
                if position == 1 and prev_ratio < prev_m and r >= mm:
                    crossed_back = True
                elif position == -1 and prev_ratio > prev_m and r <= mm:
                    crossed_back = True

            timed_out = bars_in_pos >= hold_max

            if crossed_back or timed_out:
                if position == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0 and v:
            if barato_vals[i]:
                ec_flag = False
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif caro_vals[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0

        if not np.isnan(r):
            prev_ratio = r
        if not np.isnan(mm):
            prev_m = mm

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto