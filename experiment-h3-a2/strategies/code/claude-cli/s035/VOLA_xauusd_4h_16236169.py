import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (5, 20, "int"),
    "n_largo": (30, 100, "int"),
    "r_entrada": (0.55, 0.90, "float"),
    "r_salida": (0.90, 1.20, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_corto, n_largo, r_entrada, r_salida):
    tr = _true_range(df)

    atr_corto = tr.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_largo = tr.rolling(window=n_largo, min_periods=n_largo).mean()

    ratio = atr_corto / atr_largo

    media_largo = df["close"].rolling(window=n_largo, min_periods=n_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_atr"] = ratio
    out["media_largo"] = media_largo
    out["close_sobre_media"] = df["close"] - media_largo

    return out


def generate_signals(df, n_corto, n_largo, r_entrada, r_salida):
    ind = indicators(df, n_corto, n_largo, r_entrada, r_salida)

    ratio = ind["ratio_atr"]
    close = df["close"]
    media_largo = ind["media_largo"]

    # Todas las condiciones se evalúan sobre barras ya cerradas; la señal
    # calculada con el cierre de la barra t se ejecuta en la apertura de t+1
    # por convención del backtester.
    condicion_calma = ratio < r_entrada
    condicion_tendencia = close > media_largo

    entries = (condicion_calma & condicion_tendencia).fillna(False)

    condicion_vuelve_vol = ratio > r_salida
    condicion_rompe_media = close < media_largo

    exits = (condicion_vuelve_vol | condicion_rompe_media).fillna(False)

    return entries, exits