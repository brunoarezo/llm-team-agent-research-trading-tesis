import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "lookback_corto": (2, 12, "int"),
    "ratio_min": (1.2, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, lookback_corto, ratio_min):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv

    # retorno absoluto reciente de cada pata, para atribuir la dislocación
    ret_a = log_a.diff(lookback_corto).abs()
    ret_b = log_b.diff(lookback_corto).abs()

    eps = 1e-12
    ratio_a_sobre_b = ret_a / (ret_b + eps)
    ratio_b_sobre_a = ret_b / (ret_a + eps)

    # signo del movimiento de cada pata en la ventana corta
    dir_a = log_a.diff(lookback_corto)
    dir_b = log_b.diff(lookback_corto)

    # la caida de audusd empujo el spread hacia abajo, y su movimiento domina sobre nzdusd
    causado_por_a_bajando = (dir_a < 0) & (ratio_a_sobre_b >= ratio_min)
    # la subida de nzdusd empujo el spread hacia abajo, y su movimiento domina sobre audusd
    causado_por_b_subiendo = (dir_b > 0) & (ratio_b_sobre_a >= ratio_min)
    dislocacion_barata = causado_por_a_bajando | causado_por_b_subiendo

    # simetrico: spread caro por audusd subiendo en exceso o nzdusd bajando en exceso
    causado_por_a_subiendo = (dir_a > 0) & (ratio_a_sobre_b >= ratio_min)
    causado_por_b_bajando = (dir_b < 0) & (ratio_b_sobre_a >= ratio_min)
    dislocacion_cara = causado_por_a_subiendo | causado_por_b_bajando

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a_corto"] = ret_a
    out["ret_b_corto"] = ret_b
    out["dislocacion_barata"] = dislocacion_barata
    out["dislocacion_cara"] = dislocacion_cara
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, lookback_corto, ratio_min):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, lookback_corto, ratio_min)
    z = ind["z"]
    barata = ind["dislocacion_barata"]
    cara = ind["dislocacion_cara"]

    valido = z.notna()

    entradas_largo = valido & (z < -umbral_entrada) & barata & (~cara)
    entradas_corto = valido & (z > umbral_entrada) & cara & (~barata)

    # nunca ambas a la vez en la misma barra
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = valido & ((z >= -umbral_salida) | (z < -2 * umbral_entrada))
    salidas_corto = valido & ((z <= umbral_salida) | (z > 2 * umbral_entrada))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto