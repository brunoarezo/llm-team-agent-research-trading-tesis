import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lwin": (60, 400, "int"),
    "z_in": (1.5, 4.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "vol_win": (10, 80, "int"),
    "vol_k": (1.05, 2.0, "float"),
}


def _spread_stats(df_a, df_b, lwin):
    r = np.log(df_a["close"]) - np.log(df_b["close"])
    media = r.rolling(lwin, min_periods=lwin).mean()
    sd = r.rolling(lwin, min_periods=lwin).std(ddof=0)
    z = (r - media) / sd.replace(0, np.nan)
    return r, media, sd, z


def indicators(df_a, df_b, lwin, z_in, z_out, vol_win, vol_k):
    r, media, sd, z = _spread_stats(df_a, df_b, lwin)

    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()
    vol_a = ret_a.rolling(vol_win, min_periods=vol_win).std(ddof=0)
    vol_b = ret_b.rolling(vol_win, min_periods=vol_win).std(ddof=0)
    vol_ratio_b_over_a = vol_b / vol_a.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = r
    out["media_larga"] = media
    out["sd_larga"] = sd
    out["zscore"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["vol_ratio_b_over_a"] = vol_ratio_b_over_a
    out["plata_domina_vol"] = vol_ratio_b_over_a > vol_k
    return out


def generate_signals(df_a, df_b, lwin, z_in, z_out, vol_win, vol_k):
    ind = indicators(df_a, df_b, lwin, z_in, z_out, vol_win, vol_k)
    z = ind["zscore"]
    dominancia_plata = ind["plata_domina_vol"]

    valid = z.notna() & dominancia_plata.notna()

    barato = valid & (z < -z_in) & dominancia_plata
    caro = valid & (z > z_in) & dominancia_plata

    entradas_largo = barato
    entradas_corto = caro

    dentro_banda = z.abs() < z_out

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_largo = dentro_banda.fillna(False)
    salidas_corto = dentro_banda.fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto