import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "vol_window": (20, 200, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_window, z_entrada, vol_window, vol_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    desvio = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    z_score = (log_ratio - media) / desvio.replace(0, np.nan)

    vol_agg = df_a["volume"] + df_b["volume"]
    vol_reciente = vol_agg.rolling(window=2, min_periods=2).sum()
    vol_mediana = vol_agg.rolling(window=vol_window, min_periods=vol_window).median()
    expansion_ratio = vol_reciente / vol_mediana.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["z_score"] = z_score
    out["vol_agg"] = vol_agg
    out["vol_reciente"] = vol_reciente
    out["vol_mediana"] = vol_mediana
    out["expansion_ratio"] = expansion_ratio

    return out


def generate_signals(df_a, df_b, z_window, z_entrada, vol_window, vol_mult, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entrada, vol_window, vol_mult, hold_max)

    z = ind["z_score"]
    expansion = ind["expansion_ratio"] > vol_mult

    z_valid = z.notna()

    spread_barato = z_valid & (z < -z_entrada) & expansion
    spread_caro = z_valid & (z > z_entrada) & expansion

    cruce_cero = z_valid & (
        ((z.shift(1) < 0) & (z >= 0)) | ((z.shift(1) > 0) & (z <= 0))
    )

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if bool(cruce_cero.iloc[i]) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if bool(cruce_cero.iloc[i]) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if bool(spread_barato.iloc[i]):
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif bool(spread_caro.iloc[i]):
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto