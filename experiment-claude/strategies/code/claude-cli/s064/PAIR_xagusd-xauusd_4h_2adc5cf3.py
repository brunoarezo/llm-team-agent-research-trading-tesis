import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_largo": (100, 800, "int"),
    "n_corto": (3, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_largo, n_corto, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media_larga = spread.rolling(window=n_largo, min_periods=n_largo).mean()
    sigma_larga = spread.rolling(window=n_largo, min_periods=n_largo).std()
    z_lento = (spread - media_larga) / sigma_larga
    d = spread - spread.shift(n_corto)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_larga": media_larga,
            "sigma_larga": sigma_larga,
            "z_lento": z_lento,
            "d": d,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_largo, n_corto, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_largo, n_corto, z_in, z_out, hold_max)
    idx = ind.index
    z = ind["z_lento"].to_numpy()
    d = ind["d"].to_numpy()
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for t in range(n):
        zt = z[t]
        dt = d[t]
        if not np.isfinite(zt) or not np.isfinite(dt):
            continue

        if position == 0:
            if zt < -z_in and dt < 0.0:
                entradas_largo[t] = True
                position = 1
                entry_bar = t
            elif zt > z_in and dt > 0.0:
                entradas_corto[t] = True
                position = -1
                entry_bar = t

        elif position == 1:
            if zt >= -z_out or (t - entry_bar) >= hold_max:
                salidas_largo[t] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            if zt <= z_out or (t - entry_bar) >= hold_max:
                salidas_corto[t] = True
                position = 0
                entry_bar = -1

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )