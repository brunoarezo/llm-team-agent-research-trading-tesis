import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (100, 500, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.0, "float"),
    "cambio_n": (2, 20, "int"),
    "frac": (0.2, 1.5, "float"),
}


def _spread_stats(df_a, df_b, ma_n):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(ma_n, min_periods=ma_n).mean()
    std = s.rolling(ma_n, min_periods=ma_n).std()
    z = (s - media) / std
    return s, media, std, z


def indicators(df_a, df_b, ma_n, z_in, z_out, cambio_n, frac):
    s, media, std, z = _spread_stats(df_a, df_b, ma_n)
    delta = s - s.shift(cambio_n)
    delta_norm = delta / std

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_larga"] = media
    out["std_larga"] = std
    out["zscore"] = z
    out["delta_reciente"] = delta
    out["delta_norm"] = delta_norm
    return out


def generate_signals(df_a, df_b, ma_n, z_in, z_out, cambio_n, frac):
    s, media, std, z = _spread_stats(df_a, df_b, ma_n)
    delta = s - s.shift(cambio_n)
    delta_norm = delta / std

    valid = z.notna() & delta_norm.notna()

    # Spread barato: z muy negativo y caída rápida reciente -> largo el spread
    entradas_largo = valid & (z < -z_in) & (delta_norm < -frac)

    # Spread caro: z muy positivo y subida rápida reciente -> corto el spread
    entradas_corto = valid & (z > z_in) & (delta_norm > frac)

    # Por seguridad, exclusividad estricta (no deberían solaparse por construcción)
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    salidas_largo = valid & (z > -z_out)
    salidas_corto = valid & (z < z_out)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto