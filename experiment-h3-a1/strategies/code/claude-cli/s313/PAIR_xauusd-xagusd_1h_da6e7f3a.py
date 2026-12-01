import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "move_bars": (5, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, z_window, move_bars, z_entry, z_exit, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a / close_b)

    mean = spread.rolling(z_window, min_periods=z_window).mean().shift(1)
    std = spread.rolling(z_window, min_periods=z_window).std().shift(1)
    spread_lag = spread.shift(1)

    z = (spread_lag - mean) / std

    ret_a = close_a.pct_change(move_bars)
    ret_b = close_b.pct_change(move_bars)

    ret_a_lag = ret_a.shift(1)
    ret_b_lag = ret_b.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["ret_a"] = ret_a_lag
    out["ret_b"] = ret_b_lag
    out["silver_drove_move"] = ret_b_lag - ret_a_lag

    return out


def generate_signals(df_a, df_b, z_window, move_bars, z_entry, z_exit, z_stop):
    ind = indicators(df_a, df_b, z_window, move_bars, z_entry, z_exit, z_stop)

    z = ind["z"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]

    valid = z.notna() & ret_a.notna() & ret_b.notna()

    silver_spiked = ret_b > ret_a
    silver_sank = ret_b < ret_a

    entradas_largo = valid & (z < -z_entry) & silver_spiked
    entradas_corto = valid & (z > z_entry) & silver_sank

    salidas_largo = valid & ((z.abs() < z_exit) | (z <= -z_stop))
    salidas_corto = valid & ((z.abs() < z_exit) | (z >= z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto