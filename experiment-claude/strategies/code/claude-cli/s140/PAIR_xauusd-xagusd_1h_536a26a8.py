import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (5, 60, "int"),
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, k, n_z, z_in, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change(k)
    ret_b = close_b.pct_change(k)
    diff = ret_a - ret_b

    diff_mean = diff.rolling(n_z).mean()
    diff_std = diff.rolling(n_z).std()
    z = (diff - diff_mean) / diff_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "diff": diff,
            "diff_mean": diff_mean,
            "diff_std": diff_std,
            "z": z,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, k, n_z, z_in, hold_max):
    ind = indicators(df_a, df_b, k, n_z, z_in, hold_max)
    z = ind["z"]
    diff = ind["diff"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    state = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_held = 0
    prev_diff = np.nan

    for i in range(len(idx)):
        zi = z.iloc[i]
        di = diff.iloc[i]

        if pd.isna(zi) or pd.isna(di):
            prev_diff = di
            continue

        cross_up = (not pd.isna(prev_diff)) and (prev_diff < 0.0) and (di >= 0.0)
        cross_down = (not pd.isna(prev_diff)) and (prev_diff > 0.0) and (di <= 0.0)

        acted = False

        if state == 1:
            bars_held += 1
            if cross_up or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_held = 0
                acted = True
        elif state == -1:
            bars_held += 1
            if cross_down or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_held = 0
                acted = True

        if state == 0 and not acted:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                state = 1
                bars_held = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                state = -1
                bars_held = 0

        prev_diff = di

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto