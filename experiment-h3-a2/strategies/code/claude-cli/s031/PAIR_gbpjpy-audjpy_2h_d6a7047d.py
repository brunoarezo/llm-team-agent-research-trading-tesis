import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 40, "int"),
    "n_z": (20, 100, "int"),
    "n_ret": (5, 40, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.1, 1.2, "float"),
}


def indicators(df_a, df_b, n_vol, n_z, n_ret, k_entrada, k_salida):
    rango_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    rango_b = (df_b["high"] - df_b["low"]) / df_b["close"]

    vol_a = rango_a.rolling(n_vol).mean()
    vol_b = rango_b.rolling(n_vol).mean()

    ratio = vol_a / (vol_b + 1e-12)
    ratio_media = ratio.rolling(n_z).mean()
    ratio_std = ratio.rolling(n_z).std()
    z = (ratio - ratio_media) / (ratio_std + 1e-12)

    ret_a = df_a["close"].pct_change(n_ret)
    ret_b = df_b["close"].pct_change(n_ret)
    ret_diff = ret_a - ret_b

    out = pd.DataFrame(
        {
            "vol_a": vol_a,
            "vol_b": vol_b,
            "ratio": ratio,
            "ratio_media": ratio_media,
            "ratio_std": ratio_std,
            "z": z,
            "ret_a": ret_a,
            "ret_b": ret_b,
            "ret_diff": ret_diff,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_vol, n_z, n_ret, k_entrada, k_salida):
    ind = indicators(df_a, df_b, n_vol, n_z, n_ret, k_entrada, k_salida)
    z = ind["z"]
    ret_diff = ind["ret_diff"]

    entradas_largo = (z <= -k_entrada) & (ret_diff < 0)
    entradas_corto = (z >= k_entrada) & (ret_diff > 0)

    salidas_largo = z.abs() <= k_salida
    salidas_corto = z.abs() <= k_salida

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto