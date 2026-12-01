import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (60, 300, "int"),
    "z_entry": (1.2, 2.5, "float"),
    "z_exit": (-0.2, 0.6, "float"),
    "z_stop": (3.0, 5.0, "float"),
    "vol_mult": (1.5, 3.0, "float"),
}


def _compute_core(df_a, df_b, z_window, vol_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=z_window, min_periods=z_window).mean()
    desv = r.rolling(window=z_window, min_periods=z_window).std()

    z = (r - media) / desv

    vol_short = max(6, z_window // 10)
    desv_corta = r.rolling(window=vol_short, min_periods=vol_short).std()

    salto_vol = desv_corta > (vol_mult * desv)

    return r, media, desv, z, desv_corta, salto_vol


def indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, vol_mult):
    r, media, desv, z, desv_corta, salto_vol = _compute_core(
        df_a, df_b, z_window, vol_mult
    )

    r_prev = r.shift(1)
    girando_arriba = r > r_prev
    girando_abajo = r < r_prev

    out = pd.DataFrame(
        {
            "r": r,
            "media_r": media,
            "desv_r": desv,
            "z": z,
            "desv_corta": desv_corta,
            "salto_vol": salto_vol.astype(float),
            "girando_arriba": girando_arriba.astype(float),
            "girando_abajo": girando_abajo.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, z_stop, vol_mult):
    r, media, desv, z, desv_corta, salto_vol = _compute_core(
        df_a, df_b, z_window, vol_mult
    )

    r_prev = r.shift(1)
    girando_arriba = r > r_prev
    girando_abajo = r < r_prev

    valido = z.notna() & salto_vol.notna() & (~salto_vol)

    entradas_largo = valido & (z < -z_entry) & girando_arriba
    entradas_corto = valido & (z > z_entry) & girando_abajo

    salidas_largo = (z >= -z_exit) | (z < -z_stop)
    salidas_corto = (z <= z_exit) | (z > z_stop)

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto