import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (30, 150, "int"),
    "n_disloc": (2, 12, "int"),
    "ratio_disloc": (1.1, 2.5, "float"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.2, 1.2, "float"),
}


def indicators(df_a, df_b, n_media, n_disloc, ratio_disloc, z_entrada, z_salida):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=n_media, min_periods=n_media).mean()
    desv = spread.rolling(window=n_media, min_periods=n_media).std()
    z = (spread - media) / desv

    ret_a = log_a.diff(n_disloc)
    ret_b = log_b.diff(n_disloc)

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    # Evita divisiones por cero cuando la pata b apenas se mueve
    a_domina = abs_ret_a > (ratio_disloc * abs_ret_b)
    b_domina = abs_ret_b > (ratio_disloc * abs_ret_a)
    dislocacion_asimetrica = a_domina | b_domina

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a_disloc"] = ret_a
    out["ret_b_disloc"] = ret_b
    out["dislocacion_asimetrica"] = dislocacion_asimetrica
    return out


def generate_signals(df_a, df_b, n_media, n_disloc, ratio_disloc, z_entrada, z_salida):
    ind = indicators(df_a, df_b, n_media, n_disloc, ratio_disloc, z_entrada, z_salida)

    z = ind["z"]
    asimetrica = ind["dislocacion_asimetrica"]

    valido = z.notna()

    entradas_largo = valido & asimetrica & (z < -z_entrada)
    entradas_corto = valido & asimetrica & (z > z_entrada)

    salidas_largo = valido & (z.abs() < z_salida)
    salidas_corto = salidas_largo.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto