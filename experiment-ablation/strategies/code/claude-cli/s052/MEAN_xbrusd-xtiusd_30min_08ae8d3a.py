import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 300, "int"),
    "umbral_entrada": (1.2, 2.6, "float"),
    "umbral_salida": (0.2, 0.8, "float"),
    "umbral_stop": (2.2, 4.0, "float"),
    "max_barras": (24, 96, "int"),
}

_LOOKBACK_RATIO = 4  # barras usadas para medir el retorno reciente de cada pata


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = close_a - close_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ret_a = close_a.pct_change(_LOOKBACK_RATIO).abs()
    ret_b = close_b.pct_change(_LOOKBACK_RATIO).abs()

    max_ret = ret_a.combine(ret_b, max)
    min_ret = ret_a.combine(ret_b, min)
    # Firma de flujo unilateral: una pata se movio al menos el doble que la otra
    unilateral = max_ret >= (2.0 * min_ret)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["unilateral"] = unilateral.fillna(False)
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["z"]
    unilateral = ind["unilateral"]

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z.iloc[i]
        if pd.isna(zi):
            continue
        uni = bool(unilateral.iloc[i])

        if position == 0:
            if uni and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif uni and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = False
            if abs(zi) < umbral_salida:
                salir = True
            elif bars_in_pos >= max_barras:
                salir = True
            elif abs(zi) > umbral_stop:
                salir = True

            if salir:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto