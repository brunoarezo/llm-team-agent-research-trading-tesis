import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "k_calma": (1.0, 4.0, "float"),
    "vol_window": (50, 200, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, k_calma, vol_window):
    # df_a = eurjpy, df_b = audjpy
    ratio = df_a["close"] / df_b["close"]

    ratio_mean = ratio.rolling(window=lookback, min_periods=lookback).mean()
    ratio_std = ratio.rolling(window=lookback, min_periods=lookback).std()

    z = (ratio - ratio_mean) / ratio_std
    z = z.replace([np.inf, -np.inf], np.nan)

    # Proxy de shock de yen/riesgo: retorno absoluto de audjpy vs su
    # volatilidad reciente (calculada sin usar la barra futura).
    audjpy_ret = df_b["close"].pct_change()
    audjpy_vol = audjpy_ret.rolling(window=vol_window, min_periods=vol_window).std()
    calma_umbral = k_calma * audjpy_vol
    calma_ok = audjpy_ret.abs() < calma_umbral

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["z"] = z
    out["audjpy_ret"] = audjpy_ret
    out["audjpy_vol"] = audjpy_vol
    out["calma_umbral"] = calma_umbral
    out["calma_ok"] = calma_ok.astype(bool)
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, k_calma, vol_window):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, k_calma, vol_window)
    z = ind["z"]
    calma_ok = ind["calma_ok"].fillna(False)

    z_valid = z.notna()

    entradas_largo = (z < -z_entry) & calma_ok & z_valid
    entradas_corto = (z > z_entry) & calma_ok & z_valid

    salida_por_reversion = (z.abs() < z_exit) & z_valid

    salidas_largo = salida_por_reversion
    salidas_corto = salida_por_reversion

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto