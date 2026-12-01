import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "desfase_umbral": (0.0005, 0.006, "float"),
    "hold_bars": (2, 12, "int"),
    "rango_n": (10, 60, "int"),
    "rango_min": (0.5, 2.0, "float"),
}


def indicators(df_a, df_b, desfase_umbral, hold_bars, rango_n, rango_min):
    open_a = df_a["open"]
    close_a = df_a["close"]
    open_b = df_b["open"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / open_a)
    ret_b = np.log(close_b / open_b)

    ret_b_aligned = ret_b.reindex(df_a.index)

    desfase = ret_a - ret_b_aligned

    rango = (df_a["high"] - df_a["low"])
    rango_media = rango.rolling(window=rango_n, min_periods=rango_n).mean()

    out = pd.DataFrame(index=df_a.index)
    out["ret_dax"] = ret_a
    out["ret_sp"] = ret_b_aligned
    out["desfase"] = desfase
    out["rango"] = rango
    out["rango_media"] = rango_media
    out["rango_umbral"] = rango_media * rango_min
    return out


def generate_signals(df_a, df_b, desfase_umbral, hold_bars, rango_n, rango_min):
    ind = indicators(df_a, df_b, desfase_umbral, hold_bars, rango_n, rango_min)

    ret_sp = ind["ret_sp"]
    desfase = ind["desfase"]
    rango_ok = ind["rango"] > ind["rango_umbral"]

    cheap = (ret_sp > 0) & (desfase < -desfase_umbral) & rango_ok
    expensive = (ret_sp < 0) & (desfase > desfase_umbral) & rango_ok

    cheap = cheap.fillna(False)
    expensive = expensive.fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    desfase_vals = desfase.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0
    entry_sign = 0.0  # sign of desfase at entry, to detect crossing back to zero

    for i in range(n):
        d = desfase_vals[i]

        if position == 0:
            if cheap_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
                entry_sign = -1.0
            elif expensive_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
                entry_sign = 1.0
        else:
            bars_in_pos += 1
            exit_now = False

            if not np.isnan(d):
                if entry_sign < 0 and d >= 0:
                    exit_now = True
                elif entry_sign > 0 and d <= 0:
                    exit_now = True

            if bars_in_pos >= hold_bars:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0
                entry_sign = 0.0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto