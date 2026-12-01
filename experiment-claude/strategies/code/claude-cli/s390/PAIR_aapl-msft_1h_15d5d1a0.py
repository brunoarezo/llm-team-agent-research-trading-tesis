import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (3, 60, "int"),
}


def _calc_core(df_a, df_b, ventana_z):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(ventana_z, min_periods=ventana_z).mean()
    desvio = log_ratio.rolling(ventana_z, min_periods=ventana_z).std()
    zscore = (log_ratio - media) / desvio.replace(0, np.nan)

    vol_actual = log_ratio.rolling(ventana_z, min_periods=ventana_z).std()
    vol_mediana_largo_plazo = vol_actual.expanding(min_periods=ventana_z).median()

    return log_ratio, media, desvio, zscore, vol_actual, vol_mediana_largo_plazo


def indicators(df_a, df_b, ventana_z, umbral_z, mult_vol, hold_max):
    log_ratio, media, desvio, zscore, vol_actual, vol_mediana_largo_plazo = _calc_core(
        df_a, df_b, ventana_z
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["vol_actual"] = vol_actual
    out["vol_mediana_largo_plazo"] = vol_mediana_largo_plazo
    out["vol_ratio"] = vol_actual / vol_mediana_largo_plazo.replace(0, np.nan)
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, mult_vol, hold_max):
    log_ratio, media, desvio, zscore, vol_actual, vol_mediana_largo_plazo = _calc_core(
        df_a, df_b, ventana_z
    )

    vol_ok = vol_actual <= (mult_vol * vol_mediana_largo_plazo)

    valid = zscore.notna() & vol_ok.notna()

    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()
    valid_vals = valid.to_numpy()
    n = len(z_vals)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if en_largo:
                barras_en_pos += 1
            if en_corto:
                barras_en_pos += 1
            continue

        z = z_vals[i]

        if en_largo:
            barras_en_pos += 1
            if z >= 0 or barras_en_pos >= hold_max:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if z <= 0 or barras_en_pos >= hold_max:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if z <= -umbral_z and vol_ok_vals[i]:
                ent_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif z >= umbral_z and vol_ok_vals[i]:
                ent_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=df_a.index)
    salidas_largo = pd.Series(sal_l, index=df_a.index)
    entradas_corto = pd.Series(ent_c, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto