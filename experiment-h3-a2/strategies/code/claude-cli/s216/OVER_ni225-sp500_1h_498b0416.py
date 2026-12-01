import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (5, 60, "int"),
    "vol_n": (10, 100, "int"),
    "umbral_mult": (0.5, 1.5, "float"),
    "hora_cierre": (0, 23, "int"),
    "hora_apertura": (0, 23, "int"),
}


def _sp500_features(df_b, vol_n):
    rng = (df_b["high"] - df_b["low"]) / df_b["close"]
    rng_median = rng.rolling(window=vol_n, min_periods=vol_n).median()
    return rng, rng_median


def _alinear_con_ni225(df_a, df_b, vol_n):
    sp_rng, sp_rng_median = _sp500_features(df_b, vol_n)

    right = pd.DataFrame({
        "ts": df_b.index,
        "sp_rng": sp_rng.values,
        "sp_rng_median": sp_rng_median.values,
    }).dropna().sort_values("ts")

    left = pd.DataFrame({"ts": df_a.index}).sort_values("ts")

    merged = pd.merge_asof(left, right, on="ts", direction="backward")
    merged.index = df_a.index

    return merged["sp_rng"], merged["sp_rng_median"]


def indicators(df_a, df_b, ma_n, vol_n, umbral_mult, hora_cierre, hora_apertura):
    ni_close = df_a["close"]
    ni_ma = ni_close.rolling(window=ma_n, min_periods=ma_n).mean()

    sp_rng_aligned, sp_rng_median_aligned = _alinear_con_ni225(df_a, df_b, vol_n)
    umbral = sp_rng_median_aligned * umbral_mult

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    is_close_hour = hour == (hora_cierre % 24)
    is_open_hour = hour == (hora_apertura % 24)

    sp500_ordenado = sp_rng_aligned < umbral
    ni225_alcista = ni_close > ni_ma

    out = pd.DataFrame({
        "ni_close": ni_close,
        "ni_ma": ni_ma,
        "sp_rng": sp_rng_aligned,
        "sp_rng_median": sp_rng_median_aligned,
        "umbral": umbral,
        "sp500_ordenado": sp500_ordenado,
        "ni225_alcista": ni225_alcista,
        "is_close_hour": is_close_hour,
        "is_open_hour": is_open_hour,
    }, index=df_a.index)

    return out


def generate_signals(df_a, df_b, ma_n, vol_n, umbral_mult, hora_cierre, hora_apertura):
    ind = indicators(df_a, df_b, ma_n, vol_n, umbral_mult, hora_cierre, hora_apertura)

    condicion_entrada = (
        ind["is_close_hour"]
        & ind["sp500_ordenado"]
        & ind["ni225_alcista"]
    ).fillna(False)

    condicion_salida = ind["is_open_hour"].fillna(False)

    entradas_largo = condicion_entrada.copy()
    salidas_largo = condicion_salida & ~entradas_largo

    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto