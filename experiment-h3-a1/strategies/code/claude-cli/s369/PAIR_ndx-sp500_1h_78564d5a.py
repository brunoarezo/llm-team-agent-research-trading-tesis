import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (120, 400, "int"),
    "n_corto": (20, 120, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "z_stop": (2.5, 5.0, "float"),
}


def _common_log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    s = np.log(close_a) - np.log(close_b)
    return s, idx


def indicators(df_a, df_b, n_largo, n_corto, z_in, z_out, z_stop):
    s, idx = _common_log_spread(df_a, df_b)

    min_periods_largo = max(2, n_largo // 2)
    sma_largo = s.rolling(window=n_largo, min_periods=min_periods_largo).mean()

    d = s - sma_largo

    min_periods_corto = max(2, n_corto // 2)
    std_corto = d.rolling(window=n_corto, min_periods=min_periods_corto).std()

    z = d / std_corto.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "s": s,
            "sma_largo": sma_largo,
            "d": d,
            "std_corto": std_corto,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_largo, n_corto, z_in, z_out, z_stop):
    ind = indicators(df_a, df_b, n_largo, n_corto, z_in, z_out, z_stop)
    idx = ind.index

    z = ind["z"]
    z_prev = z.shift(1)

    entradas_largo = (z_prev < -z_in) & z_prev.notna()
    entradas_corto = (z_prev > z_in) & z_prev.notna()

    abs_z_prev = z_prev.abs()
    salidas_largo = ((abs_z_prev <= z_out) | (abs_z_prev > z_stop)) & z_prev.notna()
    salidas_corto = salidas_largo.copy()

    entradas_largo = entradas_largo.reindex(idx, fill_value=False)
    entradas_corto = entradas_corto.reindex(idx, fill_value=False)
    salidas_largo = salidas_largo.reindex(idx, fill_value=False)
    salidas_corto = salidas_corto.reindex(idx, fill_value=False)

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    # Garantizar exclusividad: entrada largo y entrada corto no pueden coexistir
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto