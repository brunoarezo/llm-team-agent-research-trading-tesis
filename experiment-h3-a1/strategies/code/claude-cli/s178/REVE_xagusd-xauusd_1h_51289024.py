import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "vol_lookback_mult": (10, 30, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_n, vol_lookback_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    sigma = spread.rolling(ventana).std()
    z = (spread - media) / sigma

    ret_b = close_b.pct_change()
    vol_b = ret_b.rolling(vol_n).std()

    vol_lookback = vol_n * vol_lookback_mult
    vol_rank = vol_b.rolling(vol_lookback).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) if len(x.dropna()) > 0 else np.nan,
        raw=False,
    )

    regime_ok = vol_rank < 0.9

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_b"] = vol_b
    out["vol_rank"] = vol_rank
    out["regime_ok"] = regime_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_n, vol_lookback_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_n, vol_lookback_mult, hold_max)
    z = ind["z"]
    regime_ok = ind["regime_ok"].fillna(False)

    valid = z.notna()

    entradas_largo = (z < -umbral_z) & regime_ok & valid
    entradas_corto = (z > umbral_z) & regime_ok & valid

    # Aseguramos exclusividad estricta (no deberían solaparse, pero por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plana, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            zi_valid = not math.isnan(zi)
            cruzo_cero = zi_valid and zi >= 0
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_cero or tiempo_agotado:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            zi_valid = not math.isnan(zi)
            cruzo_cero = zi_valid and zi <= 0
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_cero or tiempo_agotado:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_vals[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                posicion = -1
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=df_a.index)

    entradas_largo = entradas_largo & ~salidas_largo
    entradas_corto = entradas_corto & ~salidas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto