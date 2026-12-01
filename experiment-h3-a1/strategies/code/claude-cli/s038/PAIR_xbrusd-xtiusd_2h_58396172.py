import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_med": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, n_med):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=n_med, min_periods=n_med).mean()
    vol = spread.rolling(window=n_med, min_periods=n_med).std()

    z = (spread - media) / vol.replace(0.0, np.nan)

    vol_mediana = vol.rolling(window=500, min_periods=n_med).median()

    return spread, media, vol, z, vol_mediana


def indicators(df_a, df_b, n_med, z_ent, z_sal, z_stop, hold_max):
    spread, media, vol, z, vol_mediana = _spread_zscore(df_a, df_b, n_med)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["vol_spread"] = vol
    out["vol_mediana"] = vol_mediana
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, n_med, z_ent, z_sal, z_stop, hold_max):
    spread, media, vol, z, vol_mediana = _spread_zscore(df_a, df_b, n_med)
    mult_vol = 2.5

    regimen_ok = vol <= (mult_vol * vol_mediana)
    valido = z.notna() & vol_mediana.notna() & regimen_ok

    entradas_largo = valido & (z < -z_ent)
    entradas_corto = valido & (z > z_ent)

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    ent_l_vals = entradas_largo.values
    ent_c_vals = entradas_corto.values
    val_vals = valido.values

    sal_l = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)
    ent_l_final = np.zeros(n, dtype=bool)
    ent_c_final = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valida = val_vals[i] and not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            sale = False
            if zi_valida and zi >= -z_sal:
                sale = True
            elif zi_valida and zi < -z_stop:
                sale = True
            elif barras_en_pos >= hold_max:
                sale = True
            if sale:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            sale = False
            if zi_valida and zi <= z_sal:
                sale = True
            elif zi_valida and zi > z_stop:
                sale = True
            elif barras_en_pos >= hold_max:
                sale = True
            if sale:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if ent_l_vals[i]:
                ent_l_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif ent_c_vals[i]:
                ent_c_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(ent_l_final, index=idx)
    salidas_largo_final = pd.Series(sal_l, index=idx)
    entradas_corto_final = pd.Series(ent_c_final, index=idx)
    salidas_corto_final = pd.Series(sal_c, index=idx)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )