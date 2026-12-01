import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "sma_n": (20, 200, "int"),
    "k": (1.0, 3.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df_a, df_b, vol_n, sma_n, k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()

    diff_ret = ret_a - ret_b
    diff_vol = diff_ret.rolling(vol_n).std()

    ratio = close_a / close_b
    ratio_sma = ratio.rolling(sma_n).mean()

    z_diff = diff_ret / diff_vol

    out = pd.DataFrame(index=close_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff_ret"] = diff_ret
    out["diff_vol"] = diff_vol
    out["z_diff"] = z_diff
    out["ratio"] = ratio
    out["ratio_sma"] = ratio_sma
    out["ratio_below_sma"] = ratio < ratio_sma
    out["ratio_above_sma"] = ratio > ratio_sma

    return out


def generate_signals(df_a, df_b, vol_n, sma_n, k, hold_max):
    ind = indicators(df_a, df_b, vol_n, sma_n, k, hold_max)

    z_diff = ind["z_diff"]
    ratio = ind["ratio"]
    ratio_sma = ind["ratio_sma"]

    valid = z_diff.notna() & ratio_sma.notna()

    # Spread barato: A se quedó atrás respecto a B (ret_a << ret_b) y el
    # cociente cotiza por debajo de su media -> comprar A / vender B (largo spread)
    cheap = valid & (z_diff < -k) & (ratio < ratio_sma)

    # Spread caro: A se adelantó respecto a B (ret_a >> ret_b) y el cociente
    # cotiza por encima de su media -> vender A / comprar B (corto spread)
    expensive = valid & (z_diff > k) & (ratio > ratio_sma)

    n = len(ratio)
    entradas_largo = pd.Series(False, index=ratio.index)
    entradas_corto = pd.Series(False, index=ratio.index)
    salidas_largo = pd.Series(False, index=ratio.index)
    salidas_corto = pd.Series(False, index=ratio.index)

    ratio_vals = ratio.values
    ratio_sma_vals = ratio_sma.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_ratio = np.nan
    prev_sma = np.nan

    idx = ratio.index

    for i in range(n):
        r = ratio_vals[i]
        s = ratio_sma_vals[i]

        if position == 0:
            if cheap_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            crossed_up = (
                not math.isnan(prev_ratio) and not math.isnan(prev_sma)
                and prev_ratio < prev_sma and not math.isnan(r) and not math.isnan(s)
                and r >= s
            )
            if crossed_up or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_down = (
                not math.isnan(prev_ratio) and not math.isnan(prev_sma)
                and prev_ratio > prev_sma and not math.isnan(r) and not math.isnan(s)
                and r <= s
            )
            if crossed_down or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        prev_ratio = r
        prev_sma = s

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto