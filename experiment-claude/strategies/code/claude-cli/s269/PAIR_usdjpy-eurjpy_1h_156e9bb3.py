import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_anchor": (50, 500, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, n_anchor, z_entry, z_exit, z_stop, hold_max):
    # df_a = usdjpy, df_b = eurjpy
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=n_anchor, min_periods=n_anchor).mean()
    sigma = ratio.rolling(window=n_anchor, min_periods=n_anchor).std(ddof=0)
    sigma_safe = sigma.where(sigma > 0)

    z = (ratio - media) / sigma_safe
    z_abs = z.abs()
    z_abs_prev = z_abs.shift(1)
    creciendo = z_abs > z_abs_prev

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media_ratio": media,
            "sigma_ratio": sigma,
            "z": z,
            "z_abs": z_abs,
            "z_abs_prev": z_abs_prev,
            "creciendo": creciendo,
        },
        index=common_idx,
    )
    return out


def generate_signals(df_a, df_b, n_anchor, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, n_anchor, z_entry, z_exit, z_stop, hold_max)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].to_numpy(copy=True)
    creciendo_vals = ind["creciendo"].to_numpy(copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        growing_i = bool(creciendo_vals[i]) if not np.isnan(z_vals[i]) else False

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -z_entry and growing_i:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and growing_i:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            zi_abs = abs(zi)
            salir = (zi_abs < z_exit) or (zi_abs > z_stop) or (bars_in_pos >= hold_max)

            if salir:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto