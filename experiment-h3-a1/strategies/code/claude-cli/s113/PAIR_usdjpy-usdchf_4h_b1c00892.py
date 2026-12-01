import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "mov_n": (3, 20, "int"),
    "disloc_k": (0.5, 3.0, "float"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
}


def _spread_stats(df_a, df_b, ma_n, mov_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    media = s.rolling(window=ma_n, min_periods=ma_n).mean()
    std = s.rolling(window=ma_n, min_periods=ma_n).std()
    z = (s - media) / std

    delta = s - s.shift(mov_n)
    delta_std = delta.rolling(window=ma_n, min_periods=ma_n).std()

    return s, media, std, z, delta, delta_std


def indicators(df_a, df_b, ma_n, mov_n, disloc_k, z_in, z_out):
    s, media, std, z, delta, delta_std = _spread_stats(df_a, df_b, ma_n, mov_n)

    disloc_ratio = delta.abs() / delta_std

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["delta_mov"] = delta
    out["delta_std"] = delta_std
    out["disloc_ratio"] = disloc_ratio
    return out


def generate_signals(df_a, df_b, ma_n, mov_n, disloc_k, z_in, z_out):
    s, media, std, z, delta, delta_std = _spread_stats(df_a, df_b, ma_n, mov_n)

    valid = z.notna() & delta.notna() & delta_std.notna() & (delta_std > 0)

    disloc_ratio = delta.abs() / delta_std
    es_dislocacion = valid & (disloc_ratio >= disloc_k)

    movimiento_bajista = delta < 0
    movimiento_alcista = delta > 0

    spread_barato = valid & (z <= -z_in) & es_dislocacion & movimiento_bajista
    spread_caro = valid & (z >= z_in) & es_dislocacion & movimiento_alcista

    entradas_largo = spread_barato & ~spread_caro
    entradas_corto = spread_caro & ~spread_barato

    salidas_largo = valid & (z >= -z_out)
    salidas_corto = valid & (z <= z_out)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto