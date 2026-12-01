import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_q": (1.3, 4.0, "float"),
    "ventana_actividad": (5, 60, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_q, ventana_actividad, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media_ratio = log_ratio.rolling(ventana, min_periods=ventana).mean()
    std_ratio = log_ratio.rolling(ventana, min_periods=ventana).std()
    z_ratio = (log_ratio - media_ratio) / std_ratio.replace(0, np.nan)

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    media_vol_a = vol_a.rolling(ventana_actividad, min_periods=ventana_actividad).mean()
    media_vol_b = vol_b.rolling(ventana_actividad, min_periods=ventana_actividad).mean()

    ratio_act_a = vol_a / media_vol_a.replace(0, np.nan)
    ratio_act_b = vol_b / media_vol_b.replace(0, np.nan)

    # Asimetría: una pata explota en actividad mientras la otra permanece tranquila
    explota_a = ratio_act_a >= umbral_q
    explota_b = ratio_act_b >= umbral_q
    tranquila_a = ratio_act_a < umbral_q
    tranquila_b = ratio_act_b < umbral_q

    asimetria_activa = (explota_a & tranquila_b) | (explota_b & tranquila_a)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_ratio"] = media_ratio
    out["std_ratio"] = std_ratio
    out["z_ratio"] = z_ratio
    out["ratio_actividad_a"] = ratio_act_a
    out["ratio_actividad_b"] = ratio_act_b
    out["asimetria_activa"] = asimetria_activa

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_q, ventana_actividad, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_q, ventana_actividad, hold_max)

    z = ind["z_ratio"]
    asimetria = ind["asimetria_activa"].fillna(False)

    valid = z.notna()

    spread_barato = valid & (z <= -umbral_z) & asimetria
    spread_caro = valid & (z >= umbral_z) & asimetria

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    barato_vals = spread_barato.values
    caro_vals = spread_caro.values
    valid_vals = valid.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        cruce_media = False
        if valid_vals[i] and i > 0 and not np.isnan(z_vals[i - 1]):
            cruce_media = (
                (z_vals[i - 1] < 0 and z_vals[i] >= 0)
                or (z_vals[i - 1] > 0 and z_vals[i] <= 0)
            )

        if en_largo:
            barras_en_pos += 1
            if cruce_media or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruce_media or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto