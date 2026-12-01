import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "lookback_move": (2, 20, "int"),
    "disloc_ratio": (1.1, 4.0, "float"),
}


def _log_spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana, z_entry, z_exit, lookback_move, disloc_ratio):
    s = _log_spread(df_a, df_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv

    ret_a = np.log(df_a["close"]) - np.log(df_a["close"].shift(lookback_move))
    ret_b = np.log(df_b["close"]) - np.log(df_b["close"].shift(lookback_move))

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    eps = 1e-12
    ratio_b_sobre_a = abs_ret_b / (abs_ret_a + eps)
    ratio_a_sobre_b = abs_ret_a / (abs_ret_b + eps)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ratio_b_sobre_a"] = ratio_b_sobre_a
    out["ratio_a_sobre_b"] = ratio_a_sobre_b
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, lookback_move, disloc_ratio):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, lookback_move, disloc_ratio)

    z = ind["z"]
    ratio_b_sobre_a = ind["ratio_b_sobre_a"]
    ratio_a_sobre_b = ind["ratio_a_sobre_b"]

    valid = z.notna()

    # Spread barato: z < -z_entry y la dislocación viene de la pata B (audjpy)
    dislocacion_desde_b = ratio_b_sobre_a >= disloc_ratio
    entradas_largo = valid & (z < -z_entry) & dislocacion_desde_b

    # Spread caro: z > +z_entry y la dislocación viene de la pata A (eurjpy)
    dislocacion_desde_a = ratio_a_sobre_b >= disloc_ratio
    entradas_corto = valid & (z > z_entry) & dislocacion_desde_a

    # Exclusividad mutua entre entradas
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = valid & (z > -z_exit)
    salidas_corto = valid & (z < z_exit)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto