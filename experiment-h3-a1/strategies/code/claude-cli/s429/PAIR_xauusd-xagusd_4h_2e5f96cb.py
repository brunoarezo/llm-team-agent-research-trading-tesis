import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (30, 300, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "max_hold_bars": (5, 80, "int"),
    "stop_z": (3.0, 6.0, "float"),
}


def _compute_z(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=lookback, min_periods=lookback).mean()
    sigma = ratio.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (ratio - media) / sigma.replace(0.0, np.nan)

    return ratio, media, sigma, z, idx


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars, stop_z):
    ratio, media, sigma, z, idx = _compute_z(df_a, df_b, lookback)
    z_prev_abs = z.abs().shift(1)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["sigma_ratio"] = sigma
    out["z"] = z
    out["z_abs"] = z.abs()
    out["z_abs_prev"] = z_prev_abs

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars, stop_z):
    ratio, media, sigma, z, idx = _compute_z(df_a, df_b, lookback)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_abs = np.abs(z_vals)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zai = z_abs[i]

        if np.isnan(zi):
            continue

        z_prev_abs = z_abs[i - 1] if i > 0 and not np.isnan(z_abs[i - 1]) else None

        if position == 0:
            cola_formandose = (z_prev_abs is not None) and (zai > z_prev_abs)

            if zi <= -entry_z and cola_formandose:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= entry_z and cola_formandose:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = False

            if zai <= exit_z:
                salir = True
            elif bars_in_pos >= max_hold_bars:
                salir = True
            elif zai >= stop_z:
                salir = True

            if salir:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto