import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "asim_min": (1.2, 4.0, "float"),
    "act_ma": (48, 200, "int"),
    "hold_max": (4, 96, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, asim_min, act_ma, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(ventana, min_periods=ventana).mean()
    desv = log_spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    zscore = (log_spread - media) / desv.replace(0, np.nan)

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    ma_vol_a = vol_a.rolling(act_ma, min_periods=act_ma).mean()
    ma_vol_b = vol_b.rolling(act_ma, min_periods=act_ma).mean()

    ratio_act_a = vol_a / ma_vol_a.replace(0, np.nan)
    ratio_act_b = vol_b / ma_vol_b.replace(0, np.nan)

    ratio_max = ratio_act_a.combine(ratio_act_b, max)
    ratio_min = ratio_act_a.combine(ratio_act_b, min)
    asimetria = ratio_max / ratio_min.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["ratio_act_a"] = ratio_act_a
    out["ratio_act_b"] = ratio_act_b
    out["asimetria"] = asimetria

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, asim_min, act_ma, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, asim_min, act_ma, hold_max)
    zscore = ind["zscore"]
    asimetria = ind["asimetria"]

    valido = zscore.notna() & asimetria.notna()

    condicion_asimetria = asimetria >= asim_min

    spread_barato = (zscore <= -umbral_z) & condicion_asimetria & valido
    spread_caro = (zscore >= umbral_z) & condicion_asimetria & valido

    salida_umbral = (zscore.abs() <= 0.3) & valido

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    spread_barato_arr = spread_barato.to_numpy()
    spread_caro_arr = spread_caro.to_numpy()
    salida_umbral_arr = salida_umbral.to_numpy()

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if spread_barato_arr[i]:
                posicion = 1
                barras_en_pos = 0
                ent_largo[i] = True
            elif spread_caro_arr[i]:
                posicion = -1
                barras_en_pos = 0
                ent_corto[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if salida_umbral_arr[i] or barras_en_pos >= hold_max:
                sal_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_umbral_arr[i] or barras_en_pos >= hold_max:
                sal_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=df_a.index)
    salidas_largo = pd.Series(sal_largo, index=df_a.index)
    entradas_corto = pd.Series(ent_corto, index=df_a.index)
    salidas_corto = pd.Series(sal_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto