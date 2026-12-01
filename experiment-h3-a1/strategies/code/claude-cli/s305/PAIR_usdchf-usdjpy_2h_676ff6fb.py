import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _log_spread(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(common_idx)
    close_b = df_b["close"].reindex(common_idx)
    norm_a = close_a / close_a.iloc[0]
    norm_b = close_b / close_b.iloc[0]
    spread = np.log(norm_a) - np.log(norm_b)
    return spread.reindex(df_a.index.union(df_b.index)).reindex(df_a.index)


def indicators(df_a, df_b, ventana, umbral_z=None, entry_z=None, exit_z=None, stop_z=None, hold_max=None):
    spread = _log_spread(df_a, df_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna()

    cross_down_entry = valid & (z < -entry_z) & (z_prev >= -entry_z)
    cross_up_entry = valid & (z > entry_z) & (z_prev <= entry_z)

    entradas_largo = cross_down_entry
    entradas_corto = cross_up_entry

    exit_cond = valid & (z.abs() < exit_z)
    stop_cond = valid & (z.abs() > stop_z)

    position = 0
    bars_in_pos = 0
    entradas_largo_final = pd.Series(False, index=idx)
    salidas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)
    salidas_corto_final = pd.Series(False, index=idx)

    for i, t in enumerate(idx):
        if not valid.iloc[i]:
            continue

        if position == 1:
            bars_in_pos += 1
            if exit_cond.iloc[i] or stop_cond.iloc[i] or bars_in_pos >= hold_max:
                salidas_largo_final.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_cond.iloc[i] or stop_cond.iloc[i] or bars_in_pos >= hold_max:
                salidas_corto_final.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if entradas_largo.iloc[i]:
                entradas_largo_final.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif entradas_corto.iloc[i]:
                entradas_corto_final.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )