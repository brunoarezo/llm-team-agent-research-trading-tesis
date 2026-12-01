import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
}


def _log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"]
    b = df_b.loc[idx, "close"]
    return np.log(a) - np.log(b)


def indicators(df_a, df_b, ma_n, z_in, z_stop):
    s = _log_spread(df_a, df_b)

    ma = s.rolling(window=ma_n, min_periods=ma_n).mean()
    sd = s.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)

    z = (s - ma) / sd.replace(0.0, np.nan)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = ma
    out["desviacion"] = sd
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ma_n, z_in, z_stop):
    ind = indicators(df_a, df_b, ma_n, z_in, z_stop)
    z = ind["z"]

    valid = z.notna()

    entradas_largo = valid & (z < -z_in)
    entradas_corto = valid & (z > z_in)

    z_prev = z.shift(1)
    cross_zero = valid & z_prev.notna() & (
        ((z_prev < 0) & (z >= 0)) | ((z_prev > 0) & (z <= 0))
    )

    salidas_largo = cross_zero | (valid & (z < -z_stop))
    salidas_corto = cross_zero | (valid & (z > z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto