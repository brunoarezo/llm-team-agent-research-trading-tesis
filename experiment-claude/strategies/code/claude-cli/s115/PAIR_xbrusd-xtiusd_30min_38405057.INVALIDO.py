import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (50, 400, "int"),
    "ventana_corta": (10, 80, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "vol_min": (0.0005, 0.01, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana_larga, ventana_corta, z_entrada, vol_min, hold_max):
    c = df_a["close"] / df_b["close"]

    media_larga = c.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    sigma_corta = c.rolling(window=ventana_corta, min_periods=ventana_corta).std()
    sigma_valida = sigma_corta.where(sigma_corta > 0)

    z = (c - media_larga) / sigma_valida
    vol_rel = sigma_valida / media_larga

    out = pd.DataFrame(
        {
            "cociente": c,
            "media_larga": media_larga,
            "sigma_corta": sigma_corta,
            "z": z,
            "vol_rel": vol_rel,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_larga, ventana_corta, z_entrada, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, ventana_corta, z_entrada, vol_min, hold_max)
    z = ind["z"]
    vol_rel = ind["vol_rel"]

    valid = z.notna() & vol_rel.notna()
    cond_barato = (valid & (z < -z_entrada) & (vol_rel > vol_min)).to_numpy()
    cond_caro = (valid & (z > z_entrada) & (vol_rel > vol_min)).to_numpy()

    z_prev = z.shift(1)
    cruce_zero_up = ((z_prev < 0) & (z >= 0)).fillna(False).to_numpy()
    cruce_zero_down = ((z_prev > 0) & (z <= 0)).fillna(False).to_numpy()

    n = len(z)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if cond_barato[i]:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif cond_caro[i]:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if cruce_zero_up[i] or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if cruce_zero_down[i] or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )