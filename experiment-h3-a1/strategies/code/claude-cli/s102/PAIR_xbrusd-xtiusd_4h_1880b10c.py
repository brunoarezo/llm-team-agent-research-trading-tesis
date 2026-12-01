import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "spread_n": (10, 80, "int"),
    "atr_n": (5, 40, "int"),
    "act_n": (20, 200, "int"),
    "entry_k": (0.5, 3.0, "float"),
    "act_z": (0.5, 3.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df_a, df_b, spread_n, atr_n, act_n, entry_k, act_z):
    atr_a = _atr(df_a, atr_n)
    atr_b = _atr(df_b, atr_n)

    ret_a = df_a["close"] - df_a["close"].shift(spread_n)
    ret_b = df_b["close"] - df_b["close"].shift(spread_n)

    norm_a = ret_a / atr_a
    norm_b = ret_b / atr_b

    spread_norm = norm_a - norm_b

    ratio_actividad = df_a["volume"] / df_b["volume"].replace(0, np.nan)
    ratio_mean = ratio_actividad.rolling(act_n, min_periods=act_n).mean()
    ratio_std = ratio_actividad.rolling(act_n, min_periods=act_n).std()
    z_actividad = (ratio_actividad - ratio_mean) / ratio_std

    out = pd.DataFrame(index=df_a.index)
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread_norm"] = spread_norm
    out["ratio_actividad"] = ratio_actividad
    out["ratio_actividad_media"] = ratio_mean
    out["ratio_actividad_std"] = ratio_std
    out["z_actividad"] = z_actividad
    out["entry_k"] = entry_k
    out["act_z"] = act_z
    return out


def generate_signals(df_a, df_b, spread_n, atr_n, act_n, entry_k, act_z):
    ind = indicators(df_a, df_b, spread_n, atr_n, act_n, entry_k, act_z)

    spread_norm = ind["spread_norm"]
    z_act = ind["z_actividad"].abs()

    valid = spread_norm.notna() & z_act.notna()

    cond_barato = valid & (spread_norm < -entry_k) & (z_act > act_z)
    cond_caro = valid & (spread_norm > entry_k) & (z_act > act_z)

    prev_spread = spread_norm.shift(1)
    cruza_cero = valid & (prev_spread.notna()) & (
        ((prev_spread < 0) & (spread_norm >= 0))
        | ((prev_spread > 0) & (spread_norm <= 0))
    )

    entradas_largo = cond_barato & ~cond_caro
    entradas_corto = cond_caro & ~cond_barato

    salidas_largo = cruza_cero.copy()
    salidas_corto = cruza_cero.copy()

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto