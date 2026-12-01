import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),        # ventana de la media móvil del residuo log(gbpusd)-log(audusd)
    "n_atr": (5, 50, "int"),        # ventana del ATR% usado para normalizar el residuo
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada en desviaciones normalizadas por ATR
    "z_out": (0.0, 1.0, "float"),   # umbral de salida por reversión (debe ser < z_in en magnitud)
    "z_stop": (3.0, 6.0, "float"),  # umbral de salida por ruptura de la relación (stop)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def _atr_pct(df, n_atr):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr / df["close"]


def _zscore(df_a, df_b, n_z, n_atr):
    r = np.log(df_a["close"]) - np.log(df_b["close"])
    sma_r = r.rolling(window=n_z, min_periods=n_z).mean()

    atr_pct_a = _atr_pct(df_a, n_atr)
    atr_pct_b = _atr_pct(df_b, n_atr)
    atr_pct_avg = (atr_pct_a + atr_pct_b) / 2.0

    s = (r - sma_r) / atr_pct_avg
    return r, sma_r, atr_pct_a, atr_pct_b, atr_pct_avg, s


def indicators(df_a, df_b, n_z, n_atr, z_in, z_out, z_stop):
    r, sma_r, atr_pct_a, atr_pct_b, atr_pct_avg, s = _zscore(df_a, df_b, n_z, n_atr)

    out = pd.DataFrame(index=df_a.index)
    out["spread_log"] = r
    out["spread_sma"] = sma_r
    out["atr_pct_gbpusd"] = atr_pct_a
    out["atr_pct_audusd"] = atr_pct_b
    out["atr_pct_avg"] = atr_pct_avg
    out["zscore"] = s
    out["zscore_prev"] = s.shift(1)
    out["z_in"] = z_in
    out["z_out"] = z_out
    out["z_stop"] = z_stop
    return out


def generate_signals(df_a, df_b, n_z, n_atr, z_in, z_out, z_stop):
    _, _, _, _, _, s = _zscore(df_a, df_b, n_z, n_atr)
    s_prev = s.shift(1)

    entradas_largo = (s < -z_in) & (s_prev > s)
    entradas_corto = (s > z_in) & (s_prev < s)

    salidas_largo = (s >= -z_out) | (s <= -z_stop)
    salidas_corto = (s <= z_out) | (s >= z_stop)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto