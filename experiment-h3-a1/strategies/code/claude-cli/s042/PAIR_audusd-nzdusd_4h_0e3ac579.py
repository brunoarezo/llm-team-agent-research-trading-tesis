import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (4, 20, "int"),
    "ventana_vol": (10, 80, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def _spread_retornos(df_a, df_b, ventana):
    ret_a = df_a["close"].pct_change(ventana)
    ret_b = df_b["close"].pct_change(ventana)
    spread = ret_a - ret_b
    return spread


def indicators(df_a, df_b, ventana, ventana_vol, umbral_z, hold_bars):
    spread = _spread_retornos(df_a, df_b, ventana)
    media = spread.rolling(ventana_vol, min_periods=ventana_vol).mean()
    sigma = spread.rolling(ventana_vol, min_periods=ventana_vol).std()

    z = (spread - media) / sigma.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = df_a["close"].pct_change(ventana)
    out["ret_acum_b"] = df_b["close"].pct_change(ventana)
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, ventana_vol, umbral_z, hold_bars):
    ind = indicators(df_a, df_b, ventana, ventana_vol, umbral_z, hold_bars)
    z = ind["zscore"]
    spread = ind["spread"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_arr = z.to_numpy()
    spread_arr = spread.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    spread_prev_sign = 0.0

    for i in range(n):
        zi = z_arr[i]
        si = spread_arr[i]

        if math.isnan(zi) or math.isnan(si):
            spread_prev_sign = si if not math.isnan(si) else spread_prev_sign
            continue

        cruzo_cero = False
        if posicion == 1 and spread_prev_sign < 0 and si >= 0:
            cruzo_cero = True
        elif posicion == -1 and spread_prev_sign > 0 and si <= 0:
            cruzo_cero = True

        if posicion != 0:
            barras_en_pos += 1
            expiro = barras_en_pos >= hold_bars

            if posicion == 1 and (cruzo_cero or expiro):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (cruzo_cero or expiro):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        spread_prev_sign = si

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto