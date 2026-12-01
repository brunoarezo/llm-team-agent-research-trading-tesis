import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (10, 90, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "act_ratio": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, act_ratio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # r = log(eurusd) + log(usdchf) = log(eurusd * usdchf) ~ log(eurchf implícito)
    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a + log_b

    media = r.rolling(window=z_n, min_periods=z_n).mean()
    desviacion = r.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    z = (r - media) / desviacion

    vol_a_act = df_a["volume"].rolling(window=z_n, min_periods=z_n).sum()
    vol_b_act = df_b["volume"].rolling(window=z_n, min_periods=z_n).sum()

    ratio_ab = vol_a_act / vol_b_act.replace(0, np.nan)
    ratio_ba = vol_b_act / vol_a_act.replace(0, np.nan)
    act_dominante = np.maximum(ratio_ab, ratio_ba)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_a_act"] = vol_a_act
    out["vol_b_act"] = vol_b_act
    out["act_dominante"] = act_dominante
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, act_ratio, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, act_ratio, hold_max)
    z = ind["z"]
    act_dominante = ind["act_dominante"]

    valido = z.notna() & act_dominante.notna()
    confirm_actividad = valido & (act_dominante > act_ratio)

    # spread barato -> largo eurusd / corto usdchf (largo el spread)
    spread_barato = valido & (z < -z_entrada) & confirm_actividad
    # spread caro -> corto eurusd / largo usdchf (corto el spread)
    spread_caro = valido & (z > z_entrada) & confirm_actividad
    reversion = valido & (z.abs() < z_salida)

    idx = z.index
    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    spread_barato_v = spread_barato.values
    spread_caro_v = spread_caro.values
    reversion_v = reversion.values

    for i in range(n):
        exited_this_bar = False

        if posicion == 1:
            barras_en_posicion += 1
            if reversion_v[i] or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                exited_this_bar = True
        elif posicion == -1:
            barras_en_posicion += 1
            if reversion_v[i] or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                exited_this_bar = True

        if posicion == 0 and not exited_this_bar:
            if spread_barato_v[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif spread_caro_v[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto