import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _log_ratio(df_a, df_b):
    a = df_a["close"]
    b = df_b["close"]
    common = a.index.intersection(b.index)
    a = a.loc[common]
    b = b.loc[common]
    return np.log(a / b)


def indicators(df_a, df_b, n_z, z_ent, z_sal, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    mean = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    std = log_ratio.rolling(window=n_z, min_periods=n_z).std()

    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_z, z_ent, z_sal, hold_max):
    ind = indicators(df_a, df_b, n_z, z_ent, z_sal, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            # sin dato: si estamos en posicion, seguimos contando barras
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zv <= -z_ent:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv >= z_ent:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zv >= -z_sal or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zv <= z_sal or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto