import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "vol_min": (0.3, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_stats(df_a, df_b, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    media = s.rolling(n_z, min_periods=n_z).mean()
    sigma = s.rolling(n_z, min_periods=n_z).std()
    z = (s - media) / sigma.replace(0.0, np.nan)
    sigma_med_larga = sigma.expanding(min_periods=n_z).median()
    return s, media, sigma, z, sigma_med_larga


def indicators(df_a, df_b, n_z, z_in, vol_min, hold_max):
    s, media, sigma, z, sigma_med_larga = _spread_stats(df_a, df_b, n_z)
    ratio_vol = sigma / sigma_med_larga.replace(0.0, np.nan)
    out = pd.DataFrame(
        {
            "spread": s,
            "media_spread": media,
            "sigma_spread": sigma,
            "z": z,
            "sigma_mediana_larga": sigma_med_larga,
            "ratio_vol": ratio_vol,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_in, vol_min, hold_max):
    s, media, sigma, z, sigma_med_larga = _spread_stats(df_a, df_b, n_z)

    z_prev = z.shift(1)
    ratio_vol = sigma / sigma_med_larga.replace(0.0, np.nan)
    vol_ok = ratio_vol > vol_min

    valid = z.notna() & z_prev.notna() & vol_ok

    entradas_largo = valid & (z <= -z_in) & (z_prev > -z_in)
    entradas_corto = valid & (z >= z_in) & (z_prev < z_in)

    # exclusividad estricta
    entradas_largo = entradas_largo & ~entradas_corto

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    ent_l = entradas_largo.to_numpy()
    ent_c = entradas_corto.to_numpy()
    sal_l = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            salir = (zi_valid and zi >= 0.0) or (barras_en_pos >= hold_max)
            if salir:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (zi_valid and zi <= 0.0) or (barras_en_pos >= hold_max)
            if salir:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if ent_l[i]:
                en_largo = True
                barras_en_pos = 0
            elif ent_c[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sal_l, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto